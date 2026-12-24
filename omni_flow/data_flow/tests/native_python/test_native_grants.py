"""Actual PyTorch DLPack tensors over native MM grants and real fences.

python test_native_grants.py --library /abs/libomni_flow_data_flow_v2_native.so \
    --daemon /abs/omni-data-flow-v2 [--cuda]
"""

from omni_flow.data_flow.client.forward.external import native_tensor_endpoint
import argparse
import gc
import json
import os
from pathlib import Path
import time
import unittest
from types import SimpleNamespace

import test_native_client as harness


def configure(config):
    config["pool_domains"] = {"cpu": "tmp"}
    config["tmp"]["max_cache_entries"] = 8
    config["pools"].append(dict(name="weights", slots=8, page_bytes=32, storage=dict(medium="host")))
    config["pool_domains"]["weights"] = "weight"
    if any(p["name"] == "gpu" for p in config["pools"]):
        config["pool_domains"]["gpu"] = "tmp"
        config["pools"].append(dict(name="gpu_weights", slots=8, page_bytes=32,
                                    storage=dict(medium="device", ordinal=0)))
        config["pool_domains"]["gpu_weights"] = "weight"


def tmp(client, operation, **values):
    return harness.call(client, "tmp", request=dict(operation=operation, owner=harness.owner(client), **values))


def weight(client, operation, **values):
    return harness.call(client, "cpu_weight", request=dict(operation=operation, **values))


def completed(client, request, operation):
    return json.loads(client.operation(request, operation).result(10))


def fence(grant, stream=None):
    if stream is None:
        grant.close()
    else:
        grant.record_completion(stream.cuda_stream)
        deadline = time.monotonic() + 10
        while not grant.poll():
            if time.monotonic() >= deadline:
                raise AssertionError("native device fence did not complete")
            time.sleep(0.001)
        grant.close()


class NativeGrantTest(unittest.TestCase):
    def test_retained_kv_only_native_scope_joins_original_grants_without_workspace(self):
        import asyncio
        import test_native_forward_handoff as handoff
        from omni_flow.data_flow.client.forward import NativeWorkerForward
        from omni_flow.data_flow.client.forward.external import NativeTensorSession
        from omni_flow.utils.native_runtime.asyncio import call_native
        with harness.kv_fixture(configure=lambda config: config.update(
                metadata_domain="kv-only-compute-scope", matching=dict())) as (client, _):
            parent, slots = handoff.make_parent(client, "kv-only", declared_full=True)
            producer = client.forward_producer_guard(parent, slots, "cpu")
            async def scenario():
                async def call(owner, method, **kwargs):
                    return await call_native(getattr(owner, method + "_async"),
                        harness.native.NativeCompletionPort, **kwargs)
                await call(producer, "prepare")
                capabilities = producer.capabilities_json
                await call(client, "prepare_retained_forward", capabilities=capabilities,
                    rank=0, ordinal=0, host=True, stream=0)
                for _ in range(2):
                    scope = harness.native.NativeEndpointScope()
                    session = NativeTensorSession(client, "cpu", prepared_only=True)
                    from types import SimpleNamespace
                    batch = SimpleNamespace(_omni_native_endpoint_scope=scope)
                    calls = []
                    def numerical(actual, suffix, *, prefix):
                        self.assertIs(actual, batch)
                        calls.append(actual)
                        return prefix + suffix
                    driver = harness.native.NativeBoundedNumericalDriver(numerical)
                    with self.assertRaisesRegex(ValueError, "active original endpoint claims"):
                        driver.forward(batch, ("compute boundary",), {"prefix": "actual retained KV-only "})
                    self.assertEqual(calls, [])
                    with NativeWorkerForward(client, json.loads(capabilities), device="cpu", rank=0,
                            retained=True, native_completion_scope=scope):
                        with self.assertRaisesRegex(ValueError, "original numerical thread"):
                            await asyncio.to_thread(driver.forward, batch, (), {})
                        self.assertEqual(calls, [])
                        value = driver.forward(batch, ("compute boundary",), {"prefix": "actual retained KV-only "})
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(session.grants, {})
                    receipt = session.finish(value=value, native_completion_scope=scope)
                    self.assertEqual(await call(receipt, "wait"), value)
                    with self.assertRaisesRegex(ValueError, "active original endpoint claims"):
                        driver.forward(batch, (), {})
                    self.assertEqual(len(calls), 1)
                await call(client, "finish_retained_forward", capabilities=capabilities, rank=0)
                await call(producer, "retire_private")
                self.assertTrue(producer.closed)
                await call(parent, "close")
                await call(client, "end_request_named", name="kv-only", session="kv-only", cancel=False)
                health = harness.call(client, "health")
                self.assertEqual(health["global_private_reserved_pages"], 0)
                self.assertEqual(health["global_private_quarantined_pages"], 0)
            asyncio.run(scenario())

    def test_retained_host_endpoint_ordinary_cycle_and_escaped_views(self):
        import asyncio
        import torch
        import traceback
        from omni_flow.data_flow.client.forward.external import resolve_tensor
        from omni_flow.utils.native_runtime.asyncio import call_native
        for mode in ("ordinary", "cycle", "escaped_return", "escaped_alias"):
            with self.subTest(mode=mode), harness.fixture(configure=configure) as (client, _):
                request = client.begin_request("retained-host")
                operation = client.next_id()
                capability = dict(owner=harness.owner(client), request=request,
                    operation=operation, participant=dict(rank=0, component=0))
                spec = dict(dtype="u8", shape=[1])
                descriptor = dict(native_tmp=dict(capability=capability, index=0,
                    spec=spec, read_only=False, prepared=True))
                escaped = []
                original_grants = []
                @native_tensor_endpoint(resolve_context=lambda _: (client, "cpu"), prepared_only=True)
                def endpoint(_cls, *, native_completion_scope):
                    tensor = resolve_tensor(descriptor)
                    tensor.fill_(23)
                    if mode == "cycle":
                        cycle = [tensor]
                        cycle.append(cycle)
                    elif mode == "escaped_return":
                        return tensor
                    elif mode == "escaped_alias":
                        escaped.append(tensor)

                async def scenario():
                    async def call(owner, method, **kwargs):
                        return await call_native(getattr(owner, method + "_async"),
                            harness.native.NativeCompletionPort, **kwargs)
                    await call(client, "call_json", request=json.dumps(dict(method="tmp", request=dict(
                        operation="submit_tensor", owner=harness.owner(client), request=request,
                        operation_id=operation, pool="cpu", names=["retained"], specs=[spec]))))
                    await call(client, "prepare_workspace_grants", capabilities=json.dumps([capability]),
                        ordinal=0, host=True, stream=0)
                    # The original grant alias is deliberately retained outside
                    # the claim. It must share native export sealing, not bypass
                    # it after the endpoint drops its Python claim projection.
                    claim = client.claim_workspace_grant(json.dumps(capability), 0, True, 0)
                    original = claim.grant
                    original_grants.append(original)
                    claim.finish()
                    del claim
                    receipt = endpoint(None)
                    if mode.startswith("escaped"):
                        try:
                            await call(receipt, "wait")
                        except harness.native.NativeRpcUnconfirmed as error:
                            self.assertIsNotNone(error.__cause__)
                            traceback.clear_frames(error.__traceback__)
                        else:
                            self.fail("escaped retained Host view produced a success ACK")
                        self.assertGreater(original.live_views, 0)
                        with self.assertRaises(harness.native.NativeBusy):
                            client.claim_workspace_grant(json.dumps(capability), 0, True, 0)
                    else:
                        await call(receipt, "wait")
                        self.assertEqual(original.live_views, 0)
                    with self.assertRaises(harness.native.NativeBusy):
                        original.dlpack(0, json.dumps(spec))
                    escaped.clear()
                    del receipt
                    gc.collect()
                    if not mode.startswith("escaped"):
                        # Only the next accepted original claim reopens exports.
                        next_claim = client.claim_workspace_grant(json.dumps(capability), 0, True, 0)
                        view = torch.utils.dlpack.from_dlpack(next_claim.grant.dlpack(0, json.dumps(spec)))
                        self.assertEqual(view.item(), 23)
                        del view
                        next_claim.finish()
                        del next_claim
                    await call(client, "finish_workspace_grants", capabilities=json.dumps([capability]))
                    self.assertTrue(original.closed)
                    await call(client.operation(request, operation), "result", timeout=10)
                    await call(client, "end_request_named", name="retained-host", session=None, cancel=False)
                    self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
                was_enabled = gc.isenabled()
                gc.disable()
                try:
                    asyncio.run(scenario())
                finally:
                    escaped.clear()
                    original_grants.clear()
                    if was_enabled:
                        gc.enable()

    def test_decoder_failure_releases_native_host_views_without_gc(self):
        import asyncio
        import torch
        from omni_flow.data_flow.client.forward.external import grant_tensor
        from omni_flow.compute_flow.decoder.audio_decoder.role import StreamingAudioDecoderEngine
        from omni_flow.compute_flow.decoder.audio_decoder.omni_role import TtsAudioDecoderRole
        from omni_flow.compute_flow.decoder.audio_decoder.tests.test_overlap_and_engine import _FakeHook

        class FailingHook(_FakeHook):
            def decode_batch(self, batch):
                raise ValueError("native codec input failure")

        with harness.fixture(configure=configure) as (client, _):
            spec = dict(dtype="i64", shape=[1, 2])
            tmp(client, "submit_tensor", request=1, operation_id=1, pool="cpu",
                names=["codec_input"], specs=[spec])
            grant = client.attach_grant(1, 1, host=True, read_only=False)
            native_tensor = grant_tensor(grant, 0, spec)
            native_tensor.fill_(3)
            pending_input = [{"audio_codes": native_tensor, "sequence_no": 0,
                              "generation_id": "g"}]
            del native_tensor
            async def materialize(_):
                return pending_input.pop()
            async def run():
                engine = StreamingAudioDecoderEngine(
                    FailingHook("fake", device=torch.device("cpu"), dtype=torch.float32),
                    max_batch_size=1, max_wait_ms=0)
                role = object.__new__(TtsAudioDecoderRole)
                role.engine = engine
                role.decoder_name, role.replica_epoch = "fake", "epoch"
                role.memory_manager = SimpleNamespace(get_real_tensor_async=materialize)
                try:
                    try:
                        await role.decode(SimpleNamespace(session_id="s", gc_id="r", meta={}), {}).__anext__()
                    except ValueError as error:
                        self.assertIn("native codec input failure", str(error))
                        self.assertIsNotNone(error.__traceback__)
                        self.assertEqual(grant.live_views, 0)
                        grant.close()
                        self.assertTrue(grant.closed)
                    else:
                        self.fail("decoder unexpectedly succeeded")
                finally:
                    from omni_flow.control_flow import native as control_native
                    from omni_flow.utils.native_runtime.asyncio import call_native_owned
                    await call_native_owned(engine.close_async().wait_async,
                                            control_native().NativeCompletionPort)
                    engine.scheduler.require_confirmed()
            was_enabled = gc.isenabled()
            gc.disable()
            try:
                asyncio.run(run())
            finally:
                if was_enabled:
                    gc.enable()

    def test_decoder_cuda_failure_joins_actual_stream_before_releasing_views(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        import asyncio
        import torch
        from omni_flow.data_flow.client.forward.external import grant_tensor
        from omni_flow.compute_flow.decoder.audio_decoder.role import StreamingAudioDecoderEngine
        from omni_flow.compute_flow.decoder.audio_decoder.omni_role import TtsAudioDecoderRole
        from omni_flow.compute_flow.decoder.audio_decoder.tests.test_overlap_and_engine import _FakeHook
        completed_event = torch.cuda.Event()

        class FailingHook(_FakeHook):
            def decode_batch(self, batch):
                scratch = batch.tensors["codes"].to(self.device)
                torch.cuda._sleep(50_000_000)
                scratch.add_(7)
                completed_event.record(torch.cuda.current_stream(self.device))
                raise ValueError("device codec input failure")

        with harness.fixture(device=True, configure=configure) as (client, _):
            spec = dict(dtype="i64", shape=[1, 2])
            tmp(client, "submit_tensor", request=1, operation_id=1, pool="gpu",
                names=["codec_input"], specs=[spec])
            grant = client.attach_grant(1, 1, ordinal=0, host=False, read_only=False)
            native_tensor = grant_tensor(grant, 0, spec)
            native_tensor.fill_(3)
            pending_input = [{"audio_codes": native_tensor, "sequence_no": 0,
                              "generation_id": "g"}]
            del native_tensor
            async def materialize(_):
                return pending_input.pop()
            async def run():
                engine = StreamingAudioDecoderEngine(
                    FailingHook("fake", device=torch.device("cuda:0"), dtype=torch.float32),
                    max_batch_size=1, max_wait_ms=0)
                role = object.__new__(TtsAudioDecoderRole)
                role.engine = engine
                role.decoder_name, role.replica_epoch = "fake", "epoch"
                role.memory_manager = SimpleNamespace(get_real_tensor_async=materialize)
                try:
                    try:
                        await role.decode(SimpleNamespace(session_id="s", gc_id="r", meta={}), {}).__anext__()
                    except ValueError as error:
                        self.assertIn("device codec input failure", str(error))
                        self.assertTrue(completed_event.query())
                        self.assertEqual(grant.live_views, 0)
                        fence(grant, torch.cuda.current_stream())
                        self.assertTrue(grant.closed)
                    else:
                        self.fail("decoder unexpectedly succeeded")
                finally:
                    from omni_flow.control_flow import native as control_native
                    from omni_flow.utils.native_runtime.asyncio import call_native_owned
                    await call_native_owned(engine.close_async().wait_async,
                                            control_native().NativeCompletionPort)
                    engine.scheduler.require_confirmed()
            was_enabled = gc.isenabled()
            gc.disable()
            try:
                asyncio.run(run())
            finally:
                if was_enabled:
                    gc.enable()

    def test_endpoint_collects_only_retained_native_views(self):
        from unittest.mock import patch
        import torch
        from omni_flow.data_flow.client.forward import external
        import asyncio
        from omni_flow.utils.native_runtime.asyncio import call_native
        async def external_receipt(receipt):
            return await call_native(receipt.wait_async, harness.native.NativeCompletionPort)
        collect = gc.collect
        for mode in ("ordinary", "cycle", "exception", "escaped"):
            with self.subTest(mode=mode), harness.fixture(configure=configure) as (client, _):
                spec = dict(dtype="i64", shape=[2])
                tmp(client, "submit_tensor", request=1, operation_id=1, pool="cpu",
                    names=["endpoint"], specs=[spec])
                grant = client.attach_grant(1, 1, host=True, read_only=False)
                escaped = []
                @native_tensor_endpoint(resolve_context=lambda _: (client, "cpu"))
                def endpoint(_cls, *, native_completion_scope):
                    external._ACTIVE.get().index.insert(json.dumps(dict(
                        owner=harness.owner(client), request=1, operation=1,
                        participant=dict(rank=0, component=0))), grant)
                    tensor = external.grant_tensor(grant, 0, spec)
                    tensor.fill_(17)
                    if mode == "cycle":
                        cycle = [tensor]
                        cycle.append(cycle)
                    elif mode == "escaped":
                        escaped.append(tensor)
                    elif mode == "exception":
                        raise ValueError("endpoint failed with local tensor")

                was_enabled = gc.isenabled()
                gc.disable()
                try:
                    with patch.object(external.gc, "collect", wraps=collect) as counted:
                        if mode == "exception":
                            with self.assertRaisesRegex(ValueError, "endpoint failed"):
                                asyncio.run(external_receipt(endpoint(None)))
                        elif mode == "escaped":
                            with self.assertRaises(harness.native.NativeRpcUnconfirmed):
                                asyncio.run(external_receipt(endpoint(None)))
                        else:
                            asyncio.run(external_receipt(endpoint(None)))
                        self.assertEqual(counted.call_count, int(mode in ("cycle", "escaped")))
                    if mode == "escaped":
                        self.assertEqual(grant.live_views, 1)
                        self.assertFalse(grant.closed)
                        escaped.clear()
                        grant.close()
                    self.assertEqual(grant.live_views, 0)
                    self.assertTrue(grant.closed)
                finally:
                    if was_enabled:
                        gc.enable()

    def test_cuda_native_batch_records_each_real_grant_on_owning_stream(self):
        self._check_test_cuda_native_batch_records_each_real_grant_on_owning_stream(False)

    def test_cuda_native_batch_records_each_real_grant_on_owning_stream_async(self):
        self._check_test_cuda_native_batch_records_each_real_grant_on_owning_stream(True)

    def _check_test_cuda_native_batch_records_each_real_grant_on_owning_stream(self, asynchronous):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        import torch
        import asyncio
        from omni_flow.utils.native_runtime.asyncio import call_native
        def invoke(batch, method, **kwargs):
            if asynchronous:
                return asyncio.run(call_native(getattr(batch, method + "_async"),
                    harness.native.NativeCompletionPort, **kwargs))
            return getattr(batch, method)(**kwargs)
        with harness.fixture(device=True, configure=configure) as (client, _):
            grants=[]
            stream=torch.cuda.Stream()
            for operation in (1,2):
                tmp(client,"submit_tensor",request=1,operation_id=operation,pool="gpu",
                    names=[f"batch-{operation}"],specs=[dict(dtype="i64",shape=[2])])
                grant=client.attach_grant(1,operation,host=False)
                grants.append(grant)
                with torch.cuda.stream(stream):
                    tensor=torch.utils.dlpack.from_dlpack(grant.dlpack(0,json.dumps(dict(dtype="i64",shape=[2]))))
                    tensor.fill_(operation)
                del tensor
            gc.collect()
            batch=client.grant_batch(grants)
            self.assertEqual(batch.authorize(),[])
            self.assertEqual(batch.record_completion(stream.cuda_stream,True),[])
            self.assertEqual(invoke(batch, "wait_completion", timeout=10),[])
            self.assertTrue(batch.poll())
            self.assertEqual(len(batch.record_completion(stream.cuda_stream,True)),2)
            for operation in (1,2):
                self.assertEqual(completed(client,1,operation)["state"],"tensor_ready")

    def roundtrip(self, *, device=False):
        import torch
        with harness.fixture(device=device, configure=configure) as (client, config):
            pool = "gpu" if device else "cpu"
            spec = dict(dtype="i64", shape=[2], offset=8)
            tmp(client, "submit_tensor", request=1, operation_id=1, pool=pool,
                names=["tensor"], specs=[spec])
            grant = client.attach_grant(1, 1, host=not device, read_only=False)
            tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(0, json.dumps(spec)))
            self.assertEqual(tensor.device.type, "cuda" if device else "cpu")
            tensor.fill_(17)
            alias = tensor[:1]
            del tensor
            gc.collect()
            self.assertEqual(grant.live_views, 1)
            with self.assertRaisesRegex(RuntimeError, "views"):
                grant.close()
            if device:
                with self.assertRaisesRegex(RuntimeError, "views"):
                    grant.record_completion(torch.cuda.current_stream().cuda_stream)
            del alias
            gc.collect()
            self.assertEqual(grant.live_views, 0)
            stream = torch.cuda.current_stream() if device else None
            # The default PyTorch CUDA stream is genuinely zero and must work.
            if device:
                self.assertEqual(stream.cuda_stream, 0)
            fence(grant, stream)
            self.assertTrue(grant.closed)
            with self.assertRaises(RuntimeError):
                grant.dlpack(0, json.dumps(spec))
            self.assertEqual(completed(client, 1, 1)["state"], "tensor_ready")
            tmp(client, "borrow_tensors", request=1, operation_id=2, pool=pool, names=["tensor"])
            reader = client.attach_grant(1, 2, host=not device, read_only=True)
            self.assertTrue(reader.read_only)
            tensor = torch.utils.dlpack.from_dlpack(reader.dlpack(0, json.dumps(spec)))
            self.assertEqual(tensor.tolist(), [17, 17])
            client.cancel_request(1)
            self.assertGreater(harness.call(client, "health")["tmp_used_bytes"], 0)
            del tensor
            gc.collect()
            fence(reader, stream)
            with self.assertRaises(RuntimeError):
                completed(client, 1, 2)
            client.release_request(1)
            deadline = time.monotonic() + 5
            while harness.call(client, "health")["tmp_used_bytes"]:
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.001)

    def test_host_tensor_real_grant_alias_and_cancellation(self):
        self.roundtrip()

    def test_cuda_tensor_real_grant_default_stream_and_cancellation(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        self.roundtrip(device=True)

    def test_host_weight_ready_survives_loader_and_shares_native_storage(self):
        self.weight_roundtrip()

    def test_cuda_weight_ready_survives_loader_and_shares_native_storage(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        self.weight_roundtrip(device=True)

    def weight_roundtrip(self, *, device=False):
        import torch
        with harness.fixture(device=device, configure=configure) as (loader, config):
            pool = "gpu_weights" if device else "weights"
            stream = torch.cuda.current_stream() if device else None
            key = dict(model="same-checkpoint", revision="r", tensor="shared-y")
            spec = dict(dtype="f32", shape=[2, 2])
            token = weight(loader, "acquire_tensor_load_lock", owner=harness.owner(loader), pool=pool)["token"]
            ticket = weight(loader, "begin_tensor", token=token, key=key, pool=pool, spec=spec)["ticket"]
            weight(loader, "submit_tensor", owner=harness.owner(loader), request=1, operation_id=1,
                   key=key, pool=pool, ticket=ticket, spec=spec)
            producer = loader.attach_grant(1, 1, host=not device, read_only=False)
            tensor = torch.utils.dlpack.from_dlpack(producer.dlpack(0, json.dumps(spec)))
            tensor.fill_(3.25)
            del tensor
            gc.collect()
            fence(producer, stream)
            self.assertEqual(completed(loader, 1, 1)["state"], "tensor_ready")
            loader.close()
            follower = harness.native.Client(config["socket"])
            try:
                weight(follower, "borrow_tensor", owner=harness.owner(follower), request=1,
                       operation_id=1, key=key, pool=pool, spec=spec)
                reader = follower.attach_grant(1, 1, host=not device, read_only=True)
                tensor = torch.utils.dlpack.from_dlpack(reader.dlpack(0, json.dumps(spec)))
                self.assertEqual(tensor.tolist(), [[3.25, 3.25], [3.25, 3.25]])
                del tensor
                gc.collect()
                fence(reader, stream)
                self.assertEqual(completed(follower, 1, 1)["state"], "tensor_ready")
                self.assertEqual(harness.call(follower, "health")["weight_used_bytes"], 32)
            finally:
                follower.close()

    def test_fork_child_cannot_use_or_close_parent_grant(self):
        import torch
        with harness.fixture(configure=configure) as (client, config):
            spec = dict(dtype="u8", shape=[4])
            tmp(client, "submit_tensor", request=1, operation_id=1, pool="cpu", names=["x"], specs=[spec])
            grant = client.attach_grant(1, 1, host=True, read_only=False)
            pid = os.fork()
            if pid == 0:
                try:
                    try:
                        grant.close()
                    except RuntimeError:
                        del grant
                        gc.collect()
                        os._exit(0)
                    os._exit(2)
                except BaseException:
                    os._exit(3)
            _, status = os.waitpid(pid, 0)
            self.assertEqual(os.waitstatus_to_exitcode(status), 0)
            tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(0, json.dumps(spec)))
            tensor.fill_(8)
            del tensor
            gc.collect()
            grant.close()
            self.assertEqual(completed(client, 1, 1)["state"], "tensor_ready")

    def test_host_abandonment_is_unknown_not_a_fake_ready_fence(self):
        import torch
        with harness.fixture(configure=configure) as (client, config):
            spec = dict(dtype="u8", shape=[4])
            tmp(client, "submit_tensor", request=1, operation_id=1, pool="cpu", names=["x"], specs=[spec])
            grant = client.attach_grant(1, 1, host=True, read_only=False)
            tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(0, json.dumps(spec)))
            tensor.fill_(7)
            del tensor
            gc.collect()
            del grant
            gc.collect()
            with self.assertRaisesRegex(RuntimeError, "quarantined"):
                completed(client, 1, 1)
            with self.assertRaises(RuntimeError):
                tmp(client, "read_tensor", request=1, name="x")
            self.assertEqual(harness.call(client, "health")["transfer_quarantined_bytes"], 32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--daemon", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    harness.native = harness.load_extension(args.library.resolve(strict=True))
    harness.daemon_binary = args.daemon.resolve(strict=True)
    harness.cuda = args.cuda
    unittest.main(argv=[__file__], verbosity=2)
