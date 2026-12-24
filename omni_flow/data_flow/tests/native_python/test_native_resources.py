"""Real SharedWeightV2 and Tmp framework workflows over the native MM."""
from omni_flow.compute_flow.utils.kv_resource_projection import KvResourceProjection

from omni_flow.data_flow.client.forward.external import native_tensor_endpoint
import argparse
import asyncio
import gc
import json
import os
import socket
from pathlib import Path
import sys
import threading
import time
import multiprocessing
import signal
from types import SimpleNamespace
import unittest
import weakref

sys.path.insert(0, os.environ.get("OMNI_FLOW_SOURCE_DIR", str(Path(__file__).absolute().parents[4])))
import test_native_client as harness
from test_native_grants import configure
from omni_flow.data_flow.client.resources import DataFlowV2Resources
from omni_flow.data_flow.client.tmp import DataFlowV2Tmp


class Resources(DataFlowV2Resources, DataFlowV2Tmp):
    pass


def adapter(client, *, device="cpu", model="checkpoint", revision="r1"):
    return Resources(client, {device: dict(
        weight="gpu_weights" if device.startswith("cuda") else "weights",
        tmp="gpu" if device.startswith("cuda") else "cpu")}, model=model, revision=revision)


def _external_output_parent(library, socket_path, result):
    native = harness.load_extension(Path(library))
    client = native.Client(socket_path)
    resources = adapter(client)
    request = client.begin_request("parent-output")
    result.put(resources.prepare_external_outputs(request, None, ["output"],
               [{"dtype":"u8", "shape":[512]}], "cpu"))
    time.sleep(30)


def _weight_role(library, socket_path, result, loader):
    import torch
    native = harness.load_extension(Path(library))
    client = native.Client(socket_path)
    resources = adapter(client, model="cross-process-model", revision="immutable-r1")
    resources.acquire_device_load_lock("cpu", "separate-role")
    tensor, should_load = resources.alloc_shared_weight("shared", (17,), torch.float32, "cpu")
    if should_load:
        if not loader:
            raise AssertionError("ready weight was lost when its loader exited")
        tensor.copy_(torch.arange(17, dtype=torch.float32))
        resources.mark_shared_weight_loaded("shared", "cpu")
    result.put((should_load, tensor.tolist()))
    resources.release_device_load_lock("cpu", "separate-role")
    del tensor
    gc.collect()
    resources.close_resources()
    client.close()


def _abandoned_weight_loader(library, socket_path, result):
    import torch
    native = harness.load_extension(Path(library))
    client = native.Client(socket_path)
    resources = adapter(client, model="loader-death")
    resources.acquire_device_load_lock("cpu", "doomed-role")
    ready, _ = resources.alloc_shared_weight("ready", (4,), torch.float32, "cpu")
    ready.fill_(19)
    resources.mark_shared_weight_loaded("ready", "cpu")
    loading, should_load = resources.alloc_shared_weight("unfinished", (4,), torch.float32, "cpu")
    loading.fill_(71)
    result.put(should_load)
    time.sleep(30)


def prepared_input_views(client, packet, rank):
    import asyncio
    from omni_flow.utils.native_runtime.calls import run_async
    from omni_flow.data_flow.client.forward.inputs import prepare_request_input_views_steps
    info = {}
    values, _ = asyncio.run(run_async(prepare_request_input_views_steps(
        SimpleNamespace(_native_client=client), packet, rank, info), harness.native))
    info['request_cache_input_tensors'] = values
    return values, info


def close_input_views(client, info):
    import asyncio
    from omni_flow.utils.native_runtime.calls import run_async
    from omni_flow.data_flow.client.forward.inputs import close_request_input_views_steps
    asyncio.run(run_async(close_request_input_views_steps(
        SimpleNamespace(_native_client=client), info), harness.native))


class NativeResourceTest(unittest.TestCase):
    def test_empty_bound_output_preserves_shape_and_releases_native_owner(self):
        import asyncio
        import torch
        from omni_flow.compute_flow.encoder.cache import read_tensor_bundle
        devices = ["cpu"] + (["cuda:0"] if harness.cuda else [])
        for device in devices:
            with harness.fixture(device=device.startswith("cuda"), configure=configure) as (client, _):
                resources = adapter(client, device=device)
                for shape in ((3, 0), (0, 4), (2, 2)):
                    with self.subTest(device=device, shape=shape):
                        name = f"empty-output-{device}-{shape}"
                        request = client.begin_request(name)
                        async def exercise():
                            storage = await resources.create_output_async("bundle", request, (32,), torch.uint8, device)
                            nbytes = shape[0] * shape[1] * 4
                            tensor = read_tensor_bundle(storage, {"outputs": {"empty": {
                                "dtype": "float32", "shape": shape, "offset": 16, "nbytes": nbytes,
                            }}})["empty"]
                            if not nbytes:
                                self.assertEqual(tensor.data_ptr(), 0)
                            output = await resources.wrap_output_for_return_async({"empty": tensor})
                            info = output["empty"][0]
                            self.assertEqual(tuple(info.shape), shape)
                            self.assertEqual(info.dtype, "torch.float32")
                            self.assertIsNotNone(info.source)
                            self.assertEqual(info.source["view"]["offset"], 16)
                            del tensor, storage
                            await resources.release_tmp_cache_async(request)
                        asyncio.run(exercise())
                        client.end_request_named(name)
                resources.close_resources()
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
    def test_output_batch_native_groups_exact_producers_and_restores_order(self):
        import torch
        from unittest.mock import patch
        from omni_flow.utils.native_runtime import calls
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            first = client.begin_request("batch-first")
            second = client.begin_request("batch-second")
            observed = []
            original = calls.native_call
            def capture(target, method, *args, **kwargs):
                observed.append(method)
                return original(target, method, *args, **kwargs)
            async def run():
                items = [dict(param_name=name, req_id=req, shape=(size,), dtype=torch.int64,
                              device="cpu", participants=2, producer_ranks=ranks)
                         for name, req, size, ranks in [("a",first,2,[0]),("b",first,3,[1]),
                                                       ("c",first,4,[0]),("d",second,5,[0])]]
                with patch.object(calls, "native_call", capture):
                    tensors = await resources.create_outputs_async(items)
                self.assertEqual(observed, ["create_output_batch"])
                self.assertEqual([tuple(t.shape) for t in tensors], [(2,),(3,),(4,),(5,)])
                caps = [t.__data_flow_v2_peer_allocation__["capabilities"][0] for t in tensors]
                self.assertEqual(caps[0], caps[2])
                self.assertNotEqual(caps[0]["operation"], caps[1]["operation"])
                self.assertNotEqual(caps[0]["request"], caps[3]["request"])
                tensors.clear()
                await resources.release_tmp_cache_async(first)
                await resources.release_tmp_cache_async(second)
            asyncio.run(run())
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            client.end_request_named("batch-first")
            client.end_request_named("batch-second")
            resources.close_resources()

    def test_output_batch_late_cancel_keeps_successful_group_on_original_owner(self):
        import torch
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            first = client.begin_request("partial-batch-first")
            cancelled = client.begin_request("partial-batch-cancelled")
            client.cancel_request(cancelled)
            async def run():
                with self.assertRaises(Exception):
                    await resources.create_outputs_async([
                        dict(param_name="first",req_id=first,shape=(8,),dtype=torch.int64,device="cpu"),
                        dict(param_name="second",req_id=cancelled,shape=(8,),dtype=torch.int64,device="cpu")])
                self.assertGreater(harness.call(client, "health")["tmp_used_bytes"], 0,
                                   "first group's accepted allocation remains request-owned")
                await resources.release_tmp_cache_async(first)
                await resources.release_tmp_cache_async(cancelled)
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            asyncio.run(run())
            client.end_request_named("partial-batch-first")
            client.end_request_named("partial-batch-cancelled",cancel=True)
            resources.close_resources()

    def test_output_batch_validates_all_producer_sets_before_allocation(self):
        import torch
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("invalid-output-batch")
            async def run():
                with self.assertRaisesRegex(ValueError, "producer ranks"):
                    await resources.create_outputs_async([
                        dict(param_name="valid",req_id=request,shape=(2,),dtype=torch.int64,
                             device="cpu",participants=2,producer_ranks=[0]),
                        dict(param_name="invalid",req_id=request,shape=(2,),dtype=torch.int64,
                             device="cpu",participants=3,producer_ranks=[1,1])])
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
                await resources.release_tmp_cache_async(request)
            asyncio.run(run())
            client.end_request_named("invalid-output-batch")
            resources.close_resources()

    def test_ready_output_batch_reuses_submission_layout_without_second_rpc(self):
        import torch
        for device in (["cpu", "cuda:0"] if harness.cuda else ["cpu"]):
            with self.subTest(device=device), harness.fixture(device=device != "cpu", configure=configure) as (control, config):
                calls = []
                def capture(message):
                    if message.get("method") == "tmp":
                        calls.append(message.get("request", {}).get("operation"))
                with harness.rpc_barrier_proxy(config["socket"], capture) as socket_path:
                    client = harness.native.Client(socket_path)
                    try:
                        resources = adapter(client, device=device)
                        request = client.begin_request("layout-admission")
                        tensors = resources.create_outputs([
                            dict(param_name="a", req_id=request, shape=(8,), dtype=torch.int64, device=device),
                            dict(param_name="b", req_id=request, shape=(16,), dtype=torch.uint8, device=device),
                        ])
                        self.assertEqual(calls.count("submit_tensor"), 1)
                        self.assertNotIn("producer_layout", calls)
                        tensors[0].fill_(31)
                        tensors[1].fill_(17)
                        self.assertEqual(tensors[0].tolist(), [31] * 8)
                        self.assertEqual(tensors[1].tolist(), [17] * 16)
                        del tensors
                        resources.release_tmp_cache(request)
                        resources.close_resources()
                        self.assertEqual(harness.call(control, "health")["tmp_used_bytes"], 0)
                    finally:
                        client.close()

    def test_graph_execution_publishes_raw_sync_and_async_business_outputs(self):
        import asyncio
        import torch
        import threading
        from omni_flow.control_flow.sdk.graph import GraphParser
        from omni_flow.control_flow.sdk.execution import ControlFlowEngine
        from omni_flow.control_flow.sdk.protocol import RequestKey
        from omni_flow.data_flow.client.types import AllocationInfo

        async def run():
            with harness.fixture(configure=configure) as (client, _):
                resources = adapter(client)
                plan = GraphParser('benchmark/control_flow/graph.py').compile()
                for asynchronous in (False, True):
                    threads = []
                    def frames(inputs):
                        threads.append(threading.get_ident())
                        try:
                            for index in range(3):
                                threads.append(threading.get_ident())
                                yield {'value': torch.tensor([index])}
                        finally:
                            threads.append(threading.get_ident())
                    async def async_frames(inputs):
                        for index in range(3):
                            yield {'value': AllocationInfo([], 'json', 'cpu', value=index, is_tensor=False)}
                    client.begin_request(str(asynchronous), 'publication')
                    resources._resource_request_resolver = lambda key, session=None: client.resolve_request(str(key), session)
                    engine = ControlFlowEngine(plan)
                    engine.boundary.configure_memory(resources)
                    engine.register_forward('worker.interface.constant', async_frames if asynchronous else frames,
                                            output_capture=resources._resources.capture_graph_outputs)
                    handle = await engine.start_graph_call(RequestKey('publication', str(asynchronous)), 'run', {'request': 0})
                    observed = []
                    async for frame in handle:
                        if 'value' in frame.data:
                            value = frame.data['value'][0]
                            self.assertIsInstance(value, AllocationInfo)
                            observed.append(value.value)
                    await handle.drain()
                    self.assertEqual(observed, [0, 1, 2] if asynchronous else [[0], [1], [2]])
                    if threads:
                        self.assertEqual(len(set(threads)), 1)
                        self.assertNotEqual(threads[0], threading.get_ident())
                resources.close_resources()
        asyncio.run(run())

    def test_graph_publication_is_owned_one_shot_and_preserves_stream(self):
        import torch
        import weakref
        from native_service_probe import calls
        from omni_flow.data_flow.client.types import AllocationInfo
        for device in (["cpu", "cuda:0"] if harness.cuda else ["cpu"]):
            with self.subTest(device=device), harness.fixture(device=device != "cpu", configure=configure) as (client, _):
                resources = adapter(client, device=device)
                request = client.begin_request("publication")
                stream = torch.cuda.Stream() if device != "cpu" else None
                from contextlib import nullcontext
                with torch.cuda.stream(stream) if stream else nullcontext():
                    tensor = resources.create_output("out", request, (16,), torch.int64, device)
                    tensor.copy_(torch.arange(16, device=device))
                    reference = weakref.ref(tensor)
                    info = AllocationInfo([], "json", "cpu", value={"ok": True, "big": 2**100}, is_tensor=False)
                    capsule = resources._resources.capture_graph_outputs({"out": tensor, "info": info})
                del tensor
                self.assertIsNotNone(reference())
                reply = json.loads(calls(capsule, [b"omni.graph-output/v1"])[0])
                self.assertEqual(reply["status"], "ok", reply)
                self.assertIsNone(reference())
                data = reply["fields"]
                self.assertEqual(data["info"][0]["value"]["value"], {"ok": True, "big": 2**100})
                allocation = AllocationInfo.from_json(data["out"][0]["value"])
                decoded = asyncio.run(resources.get_real_tensor_async({"out": allocation}))["out"]
                self.assertEqual(decoded.tolist(), list(range(16)))
                del decoded
                repeated = json.loads(calls(capsule, [b"omni.graph-output/v1"])[0])
                self.assertEqual(repeated["status"], "error")
                self.assertIn("already consumed", repeated["message"])
                resources.release_tmp_cache(request)
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
                resources.close_resources()

    def test_raw_batch_output_handoff_survives_batch_release(self):
        import asyncio
        import torch
        async def run():
            with harness.fixture(configure=configure) as (client, _):
                resources = adapter(client)
                resources._resource_request_resolver = lambda key, session=None: key if type(key) is int else client.resolve_request(key, session)
                batch = client.begin_request("batch")
                target = client.begin_request("member", "session")
                tensor = await resources.create_output_async("out", batch, (16,), torch.int64, "cpu")
                tensor.copy_(torch.arange(16))
                member = SimpleNamespace(request_key=SimpleNamespace(gc_id="member", session_id="session"))
                frames = await resources.handoff_batch_outputs_async("batch", {7: (member, {})}, {7: {"out": tensor, "count": 16}})
                del tensor
                await resources.release_tmp_cache_async("batch")
                output = await resources.get_real_tensor_async(frames[7])
                self.assertEqual(output["out"].tolist(), list(range(16)))
                self.assertEqual(output["count"], 16)
                del output
                await resources.release_tmp_cache_async("member", "session")
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
                resources.close_resources()
        asyncio.run(run())

    def test_native_terminal_binary_reads_cpu_cuda_subviews_and_windows(self):
        import struct
        import torch
        from native_service_probe import calls
        def capacity(config):
            configure(config)
            config["tmp"]["max_output_bytes"] = 1024 * 1024
            for pool in config["pools"]:
                if pool["name"] in ("cpu", "gpu"):
                    pool.update(page_bytes=1024 * 1024, slots=4)
        for device in (["cpu", "cuda:0"] if harness.cuda else ["cpu"]):
            with self.subTest(device=device), harness.fixture(device=device != "cpu", configure=capacity) as (client, _):
                resources = adapter(client, device=device)
                request = client.begin_request("terminal-output")
                tensor = resources.create_output("source", request, (512, 257), torch.float32, device)
                tensor.copy_(torch.arange(512 * 257, device=device).reshape(512, 257))
                view = tensor[1:, 1::2].t()
                expected = view.contiguous().cpu().numpy().tobytes()
                wire = resources.wrap_output_for_return({"x": view})["x"][0].to_dict()
                del view, tensor
                gc.collect()
                capsule, _ = resources.native_output_service()
                reads = [dict(field="x", index=0, allocation=wire, start=start, count=count)
                         for start, count in [(0, 32768), (32768, 32640), (7, 19), (65408, 0)]]
                requests = [json.dumps([read]).encode() for read in reads] * 8
                for read, reply in zip(reads * 8, calls(capsule, requests)):
                    self.assertEqual(reply[:6], b"OMRO\x01\x00")
                    self.assertEqual(struct.unpack_from("<Q", reply, 6)[0], 1)
                    length = struct.unpack_from("<Q", reply, 14)[0]
                    self.assertEqual(length, read["count"] * 4)
                    self.assertEqual(reply[22:], expected[read["start"] * 4:(read["start"] + read["count"]) * 4])
                invalid = dict(reads[0], start=65408, count=1)
                self.assertEqual(calls(capsule, [json.dumps([invalid]).encode()])[0][:6], b"OMRO\x01\x01")
                foreign = dict(wire, source=dict(wire["source"], owner={"epoch": 0, "id": 0}))
                self.assertEqual(calls(capsule, [json.dumps([dict(reads[0], allocation=foreign)]).encode()])[0][:6], b"OMRO\x01\x01")
                resources.release_tmp_cache(request)
                resources.close_resources()

    def test_native_output_batch_preserves_allocations_and_mixed_values(self):
        import asyncio
        import torch
        from omni_flow.data_flow.client.types import AllocationInfo, TensorReplicaSet
        async def run():
            with harness.fixture(configure=configure) as (client, _):
                resources = adapter(client)
                info = AllocationInfo([2], "torch.int64", "cpu", value=[4, 5], cache_hit=True, aux={"history": 7})
                values = {"existing": info, "wrapped": [info], "scalar": 9,
                          "small": torch.tensor([0.25, -0.25]),
                          "replicas": TensorReplicaSet((torch.tensor([1]), torch.tensor([1])), "equivalent"),
                          "json": {"a": [True, "x"]}}
                wrapped = await resources.wrap_output_for_return_async(values)
                self.assertIs(wrapped["existing"][0], info)
                self.assertIs(wrapped["wrapped"][0], info)
                self.assertEqual(wrapped["scalar"][0].value, 9)
                self.assertEqual(wrapped["small"][0].value, [0.25, -0.25])
                self.assertEqual([x.replica_index for x in wrapped["replicas"]], [0, 1])
                self.assertTrue(all(x.replica_group == "equivalent" for x in wrapped["replicas"]))
                self.assertEqual(wrapped["json"][0].value, {"a": [True, "x"]})
                with self.assertRaises(ValueError):
                    await resources.wrap_output_for_return_async({"bad": torch.zeros(2048)})
                resources.close_resources()
        asyncio.run(run())

    def test_numeric_vector_roundtrip_preserves_integer_range(self):
        import torch
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            for values, dtype in [
                ([0, (1 << 63) - 1, -(1 << 63)], torch.int64),
                ([0, 1 << 63, (1 << 64) - 1], torch.uint64),
                ([True, False], torch.bool),
                ([1, 0.5], torch.float32),
                ([], torch.bool),
            ]:
                with self.subTest(dtype=dtype, values=values):
                    wrapped = resources.wrap_output_for_return({"values": values})
                    result = asyncio.run(resources.get_real_tensor_async(wrapped))["values"]
                    self.assertEqual(result.dtype, dtype)
                    self.assertEqual(result.tolist(), values)
            resources.close_resources()

    def test_replica_selection_keeps_local_tensor_identity_without_serializing_values(self):
        import torch
        from omni_flow.data_flow.client.types import AllocationInfo
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            first, second = torch.arange(8192), torch.arange(8192)
            inputs = [AllocationInfo([8192], "torch.int64", "cpu", value=v)
                      for v in (first, second)]
            resolved = asyncio.run(resources.get_real_tensor_async({"x": inputs}))["x"]
            self.assertIs(resolved[0], first)
            self.assertIs(resolved[1], second)
            resources.close_resources()

    def test_native_inline_gpu_dtype_bytes_match_torch(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        import torch
        from omni_flow.data_flow.client.types import AllocationInfo
        from omni_flow.data_flow.client.resources import _DTYPES
        def capacity(config):
            configure(config)
            for pool in config["pools"]:
                pool["slots"] = 256
        with harness.fixture(device=True, configure=capacity) as (client, _):
            resources = adapter(client, device="cuda:0")
            request = client.begin_request("native-inline-dtypes")
            for dtype in _DTYPES:
                floating = dtype.is_floating_point
                values = ([0., -0., 1., -1., .1, .333333, 448., 464., 465., 65504., 65520.,
                           2**-24, 2**-25, 1.00048828125, 1.00390625, 1e38, 1e39]
                          if floating else ([0, 1, 3, 7, 63, -1, -129, -255] if dtype == torch.uint8 else [0, 1, 3, 7, 63]))
                expected = torch.tensor(values, dtype=dtype, device="cuda:0")
                inputs = {"x": [AllocationInfo([len(values)], str(dtype), "cpu", value=values)]}
                copied = resources.copy_output_to_input(request, None, inputs, {"x": "accelerator"})
                actual = asyncio.run(resources.get_real_tensor_async(copied))["x"]
                # Report every dtype mismatch, retaining the exact-byte gate
                # and releasing this dtype's resources before the next probe.
                with self.subTest(dtype=str(dtype)):
                    self.assertEqual(actual.view(torch.uint8).cpu().tolist(), expected.view(torch.uint8).cpu().tolist(), str(dtype))
                del actual, expected
                resources.release_tmp_cache(request)
            resources.close_resources()

    def test_decoded_input_reexport_preserves_request_owner(self):
        self._check_decoded_input_owner("cpu")

    def test_decoded_cuda_input_reexport_preserves_request_owner(self):
        if not harness.cuda:
            self.skipTest("CUDA tests not enabled")
        self._check_decoded_input_owner("cuda:0")

    def _check_decoded_input_owner(self, device):
        import torch
        with harness.fixture(device=device != "cpu", configure=configure) as (client, _):
            resources = adapter(client, device=device)
            producer = client.begin_request("alias-producer")
            consumers = [client.begin_request(f"alias-consumer-{i}") for i in range(8)]
            tensor = resources.create_output("shared", producer, (8,), torch.int64, device)
            tensor.copy_(torch.arange(8, device=device))
            wire = resources.wrap_output_for_return({"x": tensor[2:7:2]})
            packets = [resources.copy_output_to_input(r, None, wire, {"x": device}) for r in consumers]
            views = [asyncio.run(resources.get_real_tensor_async(packet))["x"] for packet in packets]
            self.assertEqual(len({view.data_ptr() for view in views}), 1)
            try:
                for request, view, packet in zip(consumers, views, packets):
                    exported = resources.wrap_output_for_return({"x": view})
                    self.assertEqual(exported["x"][0].source["request"], request)
                    self.assertEqual(view.tolist(), [2, 4, 6])
                    self.assertEqual(
                        exported["x"][0].source["view"], packet["x"][0].source["view"])
                # Other requests' live aliases must not retain this request.
                views[0] = None
                resources.release_tmp_cache(consumers.pop(0))
                self.assertEqual(views[-1].tolist(), [2, 4, 6])
            finally:
                del view, views, tensor
                for request in consumers:
                    resources.release_tmp_cache(request)
                resources.release_tmp_cache(producer)
                resources.close_resources()

    def test_materialize_input_validates_before_copy_and_preserves_views(self):
        import torch
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            source_request = client.begin_request("input-source")
            target_request = client.begin_request("input-target")
            tensor = resources.create_output("source", source_request, (8,), torch.int64, "cpu")
            tensor.copy_(torch.arange(8))
            wire = resources.wrap_output_for_return({"x": tensor[2:6]})
            source = wire["x"][0].source
            invalid = wire["x"][0].to_dict()
            invalid["source"] = dict(source, view={})
            with self.assertRaisesRegex(RuntimeError, "missing field.*dtype"):
                resources._resources.prepare_inputs(target_request, json.dumps({"x": [invalid]}), "{}")
            copied = [resources.copy_output_to_input(target_request, None, wire)["x"][0].source]
            self.assertEqual(copied[0]["view"], source["view"])
            self.assertEqual(copied[0]["request"], target_request)
            from omni_flow.data_flow.client.types import AllocationInfo
            result = asyncio.run(resources.get_real_tensor_async({"x": [AllocationInfo([4], "torch.int64", "cpu", source=copied[0])]}))
            self.assertEqual(result["x"].tolist(), [2, 3, 4, 5])
            del tensor, result
            gc.collect()
            resources.release_tmp_cache(target_request)
            resources.release_tmp_cache(source_request)
            resources.close_resources()

    def test_async_failed_materialization_cancels_native_request(self):
        import torch
        from omni_flow.utils.native_runtime.asyncio import call_native
        for managed in (False, True):
            with self.subTest(managed=managed), harness.fixture(configure=configure) as (client, _):
                resources = adapter(client)
                request = client.begin_request("invalid-native-input")
                tensor = resources.create_output("before-failure", request, (8,), torch.uint8, "cpu")
                del tensor
                gc.collect()
                before = harness.call(client, "health")["tmp_used_bytes"]
                self.assertGreater(before, 0)

                async def receive():
                    return await call_native(resources._resources.receive_inputs_async,
                        harness.native.NativeCompletionPort, request=request,
                        parameters_json="{", targets_json="{}", streams_json="{}",
                        managed_cleanup=managed)
                with self.assertRaisesRegex(RuntimeError, "protocol error") as caught:
                    asyncio.run(receive())
                self.assertFalse(getattr(caught.exception, "__notes__", []))
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], before if managed else 0)
                if managed:
                    tensor = resources.create_output("still-owned", request, (1,), torch.uint8, "cpu")
                    del tensor
                    asyncio.run(resources.release_tmp_cache_async(request))
                else:
                    with self.assertRaisesRegex(RuntimeError, "[Cc]ancel"):
                        resources.create_output("after-cancel", request, (1,), torch.uint8, "cpu")
                resources.close_resources()
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def test_local_materialization_aliases_shared_backing_with_independent_request_lifetimes(self):
        import asyncio
        import torch
        for device in (["cpu", "cuda:0"] if harness.cuda else ["cpu"]):
            with self.subTest(device=device), harness.fixture(device=device != "cpu", configure=configure) as (client, _):
                resources = adapter(client, device=device)
                source_request = client.begin_request("shared-view-source")
                target_request = client.begin_request("shared-view-target")
                tensor = resources.create_output("source", source_request, (8,), torch.int64, device)
                tensor.copy_(torch.arange(8, device=device))
                wire = resources.wrap_output_for_return(
                    {"left": tensor[1:4], "right": tensor[4:8]})
                before = harness.call(client, "health")["tmp_used_bytes"]
                copied = asyncio.run(resources.copy_output_to_input_async(
                    target_request, None, wire, {"left": device, "right": device}))
                after = harness.call(client, "health")["tmp_used_bytes"]
                self.assertEqual(after, before, "same-pool materialization retains the original backing")
                left, right = copied["left"][0].source, copied["right"][0].source
                self.assertEqual(left["allocation"], right["allocation"])
                self.assertEqual(left["allocation"], wire["left"][0].source["allocation"])
                self.assertEqual(left["request"], target_request)
                self.assertNotEqual(left["request"], wire["left"][0].source["request"])
                self.assertNotEqual(left["view"], right["view"])
                del tensor
                gc.collect()
                resources.release_tmp_cache(source_request)
                # The destination holds its own alias after the source request ends.
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], before)
                result = asyncio.run(resources.get_real_tensor_async(copied))
                self.assertEqual(result["left"].tolist(), [1, 2, 3])
                self.assertEqual(result["right"].tolist(), [4, 5, 6, 7])
                del result
                gc.collect()
                resources.release_tmp_cache(target_request)
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
                resources.close_resources()

    def test_same_request_repeated_output_name_preserves_earlier_tensor_binding(self):
        import torch
        from omni_flow.compute_flow.encoder.cache import read_tensor_bundle, tensor_bundle_layout
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("same-name-outputs")
            first = resources.create_output("reused", request, (8,), torch.int32, "cpu")
            first.fill_(17)
            second = resources.create_output("reused", request, (8,), torch.int32, "cpu")
            second.fill_(29)
            # Bundle subviews preserve the binding across asynchronous cache
            # preparation, even after another image reused the logical name.
            _, manifest = tensor_bundle_layout({"shape": torch.zeros(2, dtype=torch.int32)})
            view = read_tensor_bundle(first, manifest)["shape"]
            encoded = resources.wrap_output_for_return({"old": view, "new": second})
            decoded = asyncio.run(resources.get_real_tensor_async(encoded))
            self.assertEqual(decoded["old"].tolist(), [17, 17])
            self.assertEqual(decoded["new"].tolist(), [29] * 8)
            del first, second, view, decoded
            gc.collect()
            resources.release_tmp_cache(request)
            resources.close_resources()

    def test_cache_hit_materializes_into_consumer_pool_async(self):
        self._cache_hit_materializes_into_consumer_pool("cpu")

    def test_cache_hit_materializes_into_consumer_device_async(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        self._cache_hit_materializes_into_consumer_pool("cuda:0")

    def _cache_hit_materializes_into_consumer_pool(self, device):
        import torch
        def pools(config):
            configure(config)
            source = next(pool for pool in config["pools"] if pool["name"] == "cpu")
            config["pools"].append(dict(source, name="cpu_other"))
            config["pool_domains"]["cpu_other"] = "tmp"
        with harness.fixture(device=device.startswith("cuda"), configure=pools) as (client, config):
            source = adapter(client)
            target_client = harness.native.Client(config["socket"])
            target = Resources(target_client, {device: dict(
                weight="gpu_weights" if device.startswith("cuda") else "weights",
                tmp="gpu" if device.startswith("cuda") else "cpu_other")},
                               model="checkpoint", revision="r1")
            request = client.begin_request("cross-pool-cache")
            target_request = target_client.begin_request("cache-consumer")
            async def exercise():
                original = await source.create_output_async("source", request, (8,), torch.int32, "cpu")
                original.fill_(37)
                await source.publish_output_async("source", request, "cpu", "portable-key", aux={"label": 7})
                hit, aux = await target.create_output_async("target", target_request, None, None, device,
                    cache_key="portable-key", query_only=True)
                self.assertEqual(hit.tolist(), [37] * 8)
                self.assertEqual(str(hit.device), device)
                self.assertTrue(aux.cache_hit)
                self.assertEqual(aux.aux, {"label": 7})
                self.assertNotEqual(hit.data_ptr(), original.data_ptr())
                same, _ = await source.create_output_async("same", request, None, None, "cpu",
                    cache_key="portable-key", query_only=True)
                self.assertEqual(same.data_ptr(), original.data_ptr())
                miss, _ = await target.create_output_async("miss", target_request, None, None, device,
                    cache_key="absent-key", query_only=True)
                self.assertIsNone(miss)
                target_client.cancel_request(target_request)
                with self.assertRaises((RuntimeError, ValueError)):
                    await target.create_output_async("cancelled", target_request, None, None, device,
                        cache_key="portable-key", query_only=True)
                del original, hit, same
                await target.release_tmp_cache_async(target_request)
                await source.release_tmp_cache_async(request)
            asyncio.run(exercise())
            target.close_resources()
            source.close_resources()
            target_client.close()

    def test_same_request_cache_hits_keep_each_allocation_identity(self):
        import torch
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("cache-hit-identities")
            first = resources.create_output("first", request, (8,), torch.int32, "cpu")
            second = resources.create_output("second", request, (8,), torch.int32, "cpu")
            first.fill_(17)
            second.fill_(29)
            resources.publish_output("first", request, "cpu", "key-first")
            resources.publish_output("second", request, "cpu", "key-second")
            older, _ = resources.create_output("probe", request, None, None, "cpu", cache_key="key-first", query_only=True)
            newer, _ = resources.create_output("probe", request, None, None, "cpu", cache_key="key-second", query_only=True)
            encoded = resources.wrap_output_for_return({"old": older, "new": newer})
            decoded = asyncio.run(resources.get_real_tensor_async(encoded))
            self.assertEqual(decoded["old"].tolist(), [17] * 8)
            self.assertEqual(decoded["new"].tolist(), [29] * 8)
            self.assertNotEqual(encoded["old"][0].source["name"], encoded["new"][0].source["name"])
            del first, second, older, newer, decoded
            gc.collect()
            resources.release_tmp_cache(request)
            resources.close_resources()

    def test_compute_program_capacity_wait_allows_same_worker_release(self):
        import asyncio
        import torch
        from omni_flow.utils.native_runtime import asyncio as bridge
        from omni_flow.utils.native_runtime.calls import adapter_call, run_async
        with harness.fixture(configure=configure) as (client, config):
            resources = adapter(client)
            native = harness.native
            holder = client.begin_request("compute-holder")
            waiter = client.begin_request("compute-waiter")
            pool = next(p for p in config["pools"] if p["name"] == "cpu")
            owned = [resources.create_output("held", holder,
                (pool["slots"] * pool["page_bytes"],), torch.uint8, "cpu")]
            threads = []
            started = threading.Event()
            def compute():
                try:
                    threads.append(threading.get_ident())
                    started.set()
                    tensors = yield adapter_call(resources, "create_outputs", [dict(
                        param_name="resumed", req_id=waiter, shape=(32,),
                        dtype=torch.uint8, device="cpu")])
                    threads.append(threading.get_ident())
                    tensors[0].fill_(43)
                    return tensors[0]
                finally:
                    threads.append(threading.get_ident())
            async def exercise():
                sessions = [native.NativeBusinessSession() for _ in range(5)]
                async def call(session, callback):
                    return await bridge.call_business(session, native.NativeCompletionPort, callback)
                ids = [await call(session, threading.get_ident) for session in sessions]
                self.assertEqual(ids[0], ids[4])
                pending = asyncio.create_task(run_async(compute(), native,
                    business_session=sessions[4], business_steps=True))
                try:
                    deadline = time.monotonic() + 5
                    while not started.is_set() or not harness.call(client, "health")["allocation_scheduler"]["statuses"].get("waiting_capacity"):
                        if time.monotonic() > deadline:
                            self.fail("compute program never entered capacity wait")
                        await asyncio.sleep(.005)
                    self.assertFalse(pending.done())
                    def release():
                        owned.clear()
                        resources.release_tmp_cache(holder)
                    # The release has the very same pinned worker as the waiter.
                    await asyncio.wait_for(call(sessions[0], release), 2)
                    tensor = await asyncio.wait_for(asyncio.shield(pending), 5)
                    self.assertEqual(tensor.tolist(), [43] * 32)
                    del tensor
                    self.assertEqual(threads, [ids[4]] * 3)
                finally:
                    client.cancel_request(waiter)
                    await asyncio.wait_for(asyncio.gather(pending, return_exceptions=True), 5)
                    owned.clear()
                    resources.release_tmp_cache(holder)
            asyncio.run(exercise())
            gc.collect()
            resources.release_tmp_cache(waiter)
            resources.close_resources()
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def input_view_batch(self, device):
        import torch
        from unittest.mock import patch
        from omni_flow.utils.native_runtime import calls
        with harness.fixture(device=device.startswith("cuda"), configure=configure) as (client, _):
            resources = adapter(client, device=device)
            request = client.begin_request("input-view-batch")
            async def exercise():
                outputs = await resources.create_outputs_async([
                    dict(param_name=f"value-{i}", req_id=request, shape=(8,),
                         dtype=torch.int32, device=device) for i in range(4)])
                for i, tensor in enumerate(outputs):
                    tensor.fill_(i + 30)
                fields = await resources.wrap_output_for_return_async({
                    **{f"v-{i}": tensor[2:6] for i, tensor in enumerate(outputs)}, "scalar": 7})
                packet = {"values": [fields[f"v-{i}"][0] for i in range(4)],
                          "scalar": fields["scalar"]}
                original = calls.business_call
                observed = []
                def capture(fn, *args, **kwargs):
                    observed.append(fn.__name__)
                    return original(fn, *args, **kwargs)
                with patch.object(calls, "business_call", side_effect=capture):
                    decoded = await resources.get_real_tensor_async(packet)
                self.assertEqual(observed, [])  # Native projection performs no Python framework dispatch.
                self.assertEqual(decoded["scalar"], 7)
                self.assertEqual([v.tolist() for v in decoded["values"]],
                                 [[i + 30] * 4 for i in range(4)])
                for source, value, output in zip(packet["values"], decoded["values"], outputs):
                    self.assertEqual(value.data_ptr(), output[2:].data_ptr())
                    self.assertEqual(value.__data_flow_v2_output_binding__[:2],
                                     (source.source["request"], source.source["name"]))
                del source, value, output, tensor, decoded, outputs
                await asyncio.sleep(0)
                await resources.release_tmp_cache_async(request)
                await resources.close_resources_async()
            asyncio.run(asyncio.wait_for(exercise(), 30))
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def test_input_view_batch_cpu(self):
        self.input_view_batch("cpu")

    def test_input_view_batch_cuda(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        self.input_view_batch("cuda:0")

    def test_input_view_batch_retained_error_drops_adapted_siblings(self):
        import torch
        from omni_flow.data_flow.client.tmp import _input_views
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("input-view-failure")
            async def exercise():
                outputs = await resources.create_outputs_async([
                    dict(param_name=f"value-{i}", req_id=request, shape=(8,),
                         dtype=torch.int32, device="cpu") for i in range(2)])
                packet = await resources.wrap_output_for_return_async({
                    f"v-{i}": tensor for i, tensor in enumerate(outputs)})
                sources = [packet[f"v-{i}"][0].source for i in range(2)]
                from omni_flow.utils.native_runtime.asyncio import call_native
                handles = await call_native(resources._resources.get_input_views_async,
                    harness.native.NativeCompletionPort,
                    sources_json=json.dumps([(source, "cpu") for source in sources]))
                # Fail after the first view has been created. The traceback is
                # deliberately kept live while the original request is drained.
                sources[1] = dict(sources[1], view=dict(sources[1]["view"], shape=[999999]))
                retained = None
                try:
                    _input_views(handles, [("values", i, source, "cpu")
                                           for i, source in enumerate(sources)])
                except Exception as error:
                    retained = error
                self.assertIsNotNone(retained)
                self.assertIsNotNone(retained.__traceback__)
                del handles, outputs
                await asyncio.sleep(0)
                await resources.release_tmp_cache_async(request)
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
                await resources.close_resources_async()
            asyncio.run(asyncio.wait_for(exercise(), 30))

    def test_multiple_inline_cuda_inputs_share_batch_and_stream_fence(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        import asyncio
        from omni_flow.data_flow.client.types import AllocationInfo
        with harness.fixture(device=True, configure=configure) as (client, _):
            resources = adapter(client, device="cuda:0")
            request = client.begin_request("inline-batch")
            inputs = {f"input-{i}": [AllocationInfo([3], "torch.float32", "cpu",
                value=[i, i + 1, i + 2], is_tensor=True)] for i in range(4)}
            async def run():
                copied = await resources.copy_output_to_input_async(request, None, inputs,
                    {key: "accelerator" for key in inputs})
                values = await resources.get_real_tensor_async(copied)
                self.assertEqual({k: v.tolist() for k, v in values.items()},
                    {f"input-{i}": [i, i + 1, i + 2] for i in range(4)})
            asyncio.run(run())
            gc.collect()
            resources.release_tmp_cache(request)
            resources.close_resources()
            client.end_request_named("inline-batch")

    def async_tensor_roundtrip(self, device):
        import asyncio
        import torch
        from unittest.mock import patch
        with harness.fixture(device=device.startswith("cuda"), configure=configure) as (client, _):
            resources = adapter(client, device=device)
            request = client.begin_request("async-tensor-export")
            async def exercise():
                tensors = await resources.create_outputs_async([dict(param_name="values",
                    req_id=request, shape=(8,), dtype=torch.int32, device=device)])
                tensor = tensors.pop()
                stream = torch.cuda.Stream(device=device) if device.startswith("cuda") else None
                from contextlib import nullcontext
                with torch.cuda.stream(stream) if stream is not None else nullcontext():
                    tensor.fill_(37)
                    # Removing Python's binding exercises native address lookup;
                    # the sliced Tensor still retains its physical MM owner.
                    alias = tensor[2:6]
                    with patch("concurrent.futures.ThreadPoolExecutor.submit",
                               side_effect=AssertionError("Python IO executor")):
                        encoded = await resources.wrap_output_for_return_async({"values": alias})
                        decoded = await resources.get_real_tensor_async(encoded)
                    self.assertEqual(decoded["values"].tolist(), [37] * 4)
                    bound = await resources.wrap_output_for_return_async({"values": tensor})
                    bound_decoded = await resources.get_real_tensor_async(bound)
                    self.assertEqual(bound_decoded["values"].tolist(), [37] * 8)
                references = [weakref.ref(value) for value in (decoded["values"], bound_decoded["values"], alias, tensor)]
                del decoded, bound_decoded, alias, tensor
                # The asyncio wakeup callback still owns the completed Future's
                # result until this task yields. Release that real observer first.
                await asyncio.sleep(0)
                self.assertTrue(all(reference() is None for reference in references))
                await resources.release_tmp_cache_async(request)
                await resources.close_resources_async()
            asyncio.run(asyncio.wait_for(exercise(), 30))
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def test_failed_compute_program_releases_views_before_request_drain(self):
        import asyncio
        import torch
        from omni_flow.utils.native_runtime.calls import adapter_call, run_async
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("failed-compute-program")
            def program():
                tensor = yield adapter_call(resources, "create_output", "borrowed",
                    req_id=request, shape=(8,), dtype=torch.int32, device="cpu")
                tensor.fill_(37)
                raise ValueError("injected after materialization")
            async def exercise():
                retained_error = None
                try:
                    await run_async(program(), harness.native, business_steps=True)
                except ValueError as error:
                    retained_error = error
                self.assertIsNotNone(retained_error)
                self.assertIsNotNone(retained_error.__traceback__)
                # Retain diagnostics through physical release; no gc/sleep.
                await resources.release_tmp_cache_async(request)
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
                await resources.close_resources_async()
            asyncio.run(exercise())
            client.end_request_named("failed-compute-program")

    def test_async_tensor_materialization_export_cpu(self):
        self.async_tensor_roundtrip("cpu")

    def test_async_tensor_materialization_export_cuda(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        self.async_tensor_roundtrip("cuda:0")

    def concurrent_tensor_exports(self, device):
        import asyncio
        import torch
        from unittest.mock import patch

        def capacity(config):
            configure(config)
            for pool in config['pools']:
                if config['pool_domains'].get(pool['name']) == 'tmp':
                    pool['slots'] = max(pool['slots'], 128)

        with harness.fixture(device=device.startswith('cuda'), configure=capacity) as (client, _):
            resources = adapter(client, device=device)
            requests = [client.begin_request(f'concurrent-export-{i}') for i in range(32)]

            async def export(request, expected):
                for _ in range(8):
                    outputs = await resources.create_outputs_async([dict(param_name='values',
                        req_id=request, shape=(8,), dtype=torch.int32, device=device)])
                    tensor = outputs.pop()
                    tensor.fill_(expected)
                    # An alias has no Python output binding. Concurrent address
                    # lookup, descriptor capture and retirement share the pool
                    # mapping with other requests, including queued lock owners.
                    alias = tensor[1:7]
                    encoded = await resources.wrap_output_for_return_async({'values': alias})
                    decoded = await resources.get_real_tensor_async(encoded)
                    self.assertEqual(decoded['values'].tolist(), [expected] * 6)
                    references = [weakref.ref(value) for value in (decoded['values'], alias, tensor)]
                    del decoded, alias, tensor
                    await asyncio.sleep(0)  # Drop completed Future observers, not an MM IO delay.
                    self.assertTrue(all(reference() is None for reference in references))
                    await resources.release_tmp_cache_async(request)

            async def exercise():
                with patch('concurrent.futures.ThreadPoolExecutor.submit',
                           side_effect=AssertionError('Python IO executor')):
                    await asyncio.gather(*(export(request, i) for i, request in enumerate(requests)))
                await resources.close_resources_async()

            asyncio.run(asyncio.wait_for(exercise(), 60))
            self.assertEqual(harness.call(client, 'health')['tmp_used_bytes'], 0)

    def test_c32_async_tensor_exports_retire_without_starving_native_workers(self):
        self.concurrent_tensor_exports('cpu')

    def test_c32_async_cuda_tensor_exports_retire_without_starving_native_workers(self):
        if not harness.cuda:
            self.skipTest('explicit --cuda required')
        self.concurrent_tensor_exports('cuda:0')

    def export_progress_with_capacity_wait(self, same_request):
        # PyTorch/DLPack boundary regression: the allocator and waiting protocol
        # are exercised by Rust tests; this covers native output discovery.
        import queue
        import torch
        with harness.fixture(configure=configure) as (client, config):
            resources = adapter(client)
            pool = next(p for p in config["pools"] if p["name"] == "cpu")
            size = pool["slots"] * pool["page_bytes"]
            first = client.begin_request("export-progress")
            holder = client.begin_request("independent-holder")
            waiting = first if same_request else client.begin_request("pending-output")
            tensor = resources.create_output("ready", first, (32,), torch.uint8, "cpu")
            tensor.fill_(42)
            occupied = resources.create_output("held", holder, (size - 32,), torch.uint8, "cpu")
            ordinary = torch.ones(8, dtype=torch.uint8)
            exported = queue.Queue()
            allocated = queue.Queue()
            before = harness.call(client, "transfer", request=dict(operation="poll_request",
                owner=harness.owner(client), request=waiting))["operations"]
            previous = max((row["operation"] for row in before), default=0)
            def allocate():
                try:
                    value = resources.create_output("pending", waiting, (32,), torch.uint8, "cpu")
                    del value
                    allocated.put("unexpected allocation")
                except BaseException as error:
                    allocated.put(type(error).__name__)
            def export():
                try:
                    if same_request:
                        # Includes producer completion; another batch in this
                        # same request must not join its completion barrier.
                        resources._resources.finish_output(first, "ready")
                        result = resources._resources.export_output(tensor.data_ptr(),
                            json.dumps({"dtype":"u8", "shape":[32]}), "cpu")
                        exported.put(json.loads(result)["view"]["shape"] == [32])
                    else:
                        # A foreign tensor must scan to a miss without waiting
                        # for any unrelated producer's capacity/mutation gate.
                        result = resources._resources.export_output(ordinary.data_ptr(),
                            json.dumps({"dtype":"u8", "shape":[8]}), "cpu")
                        exported.put(result is None)
                except BaseException as error:
                    exported.put(type(error).__name__)
            allocation_thread = threading.Thread(target=allocate, daemon=True)
            export_thread = threading.Thread(target=export, daemon=True)
            allocation_thread.start()
            completed = False
            try:
                deadline = time.monotonic() + 5
                while True:
                    rows = harness.call(client, "transfer", request=dict(operation="poll_request",
                        owner=harness.owner(client), request=waiting))["operations"]
                    if any(row["operation"] > previous for row in rows):
                        break
                    if time.monotonic() >= deadline:
                        self.fail("pending native producer was not submitted")
                    time.sleep(.005)
                self.assertTrue(allocated.empty())
                export_thread.start()
                try:
                    completed = exported.get(timeout=2)
                except queue.Empty:
                    completed = False
            finally:
                client.cancel_request(waiting)
                allocation_thread.join(5)
                if export_thread.ident is not None:
                    export_thread.join(5)
                self.assertFalse(allocation_thread.is_alive())
                self.assertFalse(export_thread.is_alive())
                del tensor, occupied, ordinary
                resources.release_tmp_cache(first)
                resources.release_tmp_cache(holder)
                if not same_request:
                    resources.release_tmp_cache(waiting)
                resources.close_resources()
            self.assertIs(completed, True, "unrelated pending output blocked export/completion")
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def test_foreign_tensor_export_does_not_wait_on_another_requests_allocation(self):
        self.export_progress_with_capacity_wait(False)

    def test_producer_completion_does_not_wait_on_another_batch_in_same_request(self):
        self.export_progress_with_capacity_wait(True)

    def test_c32_async_receive_materialization_uses_physical_native_receipts(self):
        import asyncio
        import torch
        from unittest.mock import patch
        from omni_flow.utils.native_runtime.asyncio import call_native

        def capacity(config):
            configure(config)
            for pool in config['pools']:
                if config['pool_domains'].get(pool['name']) == 'tmp':
                    pool['slots'] = max(pool['slots'], 128)

        with harness.fixture(configure=capacity) as (client, config):
            producer = adapter(client)
            source_request = client.begin_request('async-source')
            source = producer.create_output('values', source_request, (4,), torch.int32, 'cpu')
            source.copy_(torch.tensor([11, 12, 13, 14], dtype=torch.int32))
            wire = producer.wrap_output_for_return({'values': source})
            receiver_client = harness.native.Client(config['socket'])
            receiver = adapter(receiver_client)
            requests = [receiver_client.begin_request(f'async-receive-{index}') for index in range(32)]

            async def copy(request):
                copied = await receiver.copy_output_to_input_async(request, None, wire, managed_cleanup=True)
                binding = copied['values'][0].source
                # Inspect the native read descriptor via the async endpoint;
                # physical tensor access remains a framework boundary.
                handle = await call_native(receiver._resources.get_output_async,
                    harness.native.NativeCompletionPort, request=request,
                    name=binding['name'], device_name='cpu')
                from omni_flow.data_flow.client.tmp import _view
                tensor = _view(handle, binding['view'])
                self.assertEqual(tensor.tolist(), [11, 12, 13, 14])
                del tensor, handle
                await receiver.release_tmp_cache_async(request)

            async def exercise():
                with patch('concurrent.futures.ThreadPoolExecutor.submit', side_effect=AssertionError('Python IO pool')):
                    await asyncio.gather(*(copy(request) for request in requests))
            asyncio.run(asyncio.wait_for(exercise(), 30))
            del source
            producer.release_tmp_cache(source_request)
            receiver.close_resources()
            producer.close_resources()
            self.assertEqual(harness.call(client, 'health')['tmp_used_bytes'], 0)
            receiver_client.close()

    def test_async_resource_close_rejects_live_views_and_joins_concurrent_closers(self):
        import asyncio
        import torch
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("async-close")
            tensor = resources.create_outputs([dict(param_name="output", req_id=request,
                shape=(4,), dtype=torch.int32, device="cpu")])[0]
            with self.assertRaisesRegex(RuntimeError, "live views"):
                asyncio.run(resources.close_resources_async())
            del tensor
            async def close():
                await asyncio.gather(*(resources.close_resources_async() for _ in range(32)))
            asyncio.run(close())
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            client.end_request_named("async-close")

    def test_submitted_resource_close_shares_async_gate_and_physical_retirement(self):
        import torch
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("submitted-close")
            tensor = resources.create_outputs([dict(param_name="output", req_id=request,
                shape=(4,), dtype=torch.int32, device="cpu")])[0]
            with self.assertRaisesRegex(RuntimeError, "live views"):
                resources._resources.submit_close().result(timeout=10)
            del tensor
            async def close():
                submitted = resources._resources.submit_close()
                await asyncio.gather(asyncio.wrap_future(submitted), resources.close_resources_async())
            asyncio.run(close())
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            client.end_request_named("submitted-close")

    def test_async_packet_and_output_creation_without_python_io_executor(self):
        import asyncio
        import torch
        from unittest.mock import patch
        from omni_flow.data_flow.client.forward.external import NativeForwardPacket
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            resources._native_client = client
            request = client.begin_request("async-packet")
            source = torch.arange(12).reshape(3, 4)[:, ::2]
            async def prepare():
                with patch("asyncio.to_thread", side_effect=AssertionError("Python IO executor used")):
                    outputs = await resources.create_outputs_async([
                        dict(param_name="output", req_id=request, shape=(2,), dtype=torch.int32, device="cpu")])
                    self.assertEqual(outputs[0].shape, (2,))
                    outputs.clear()
                    await resources.release_tmp_cache_async(request)
                    return await NativeForwardPacket.create_async((resources, request),
                        {"input": source, "broadcast": torch.tensor([3]).expand(3)}, ["cpu", "cpu"])
            packet = asyncio.run(prepare())
            for rank in range(2):
                values, held = prepared_input_views(client, packet.values, rank)
                self.assertEqual(values["input"].tolist(), source.tolist())
                self.assertEqual(values["broadcast"].tolist(), [3, 3, 3])
                close_input_views(client, held)
            asyncio.run(packet.close_async())
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            client.end_request_named("async-packet")
            resources.close_resources()

    def test_c32_async_request_cleanup_preserves_live_views_without_python_executor(self):
        import asyncio
        import torch
        from threading import RLock
        from unittest.mock import patch
        from omni_flow.data_flow.client.manager import NativeDataFlowManager
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            manager = NativeDataFlowManager.__new__(NativeDataFlowManager)
            manager.__dict__.update(vars(resources))
            manager._resource_request_resolver = manager.resolve_request
            manager._native_client = client
            manager._sequence_cleanup = harness.native.NativeSequenceCleanup()
            manager._request_cleanup = harness.native.NativeRequestCleanup(resources._resources, manager._sequence_cleanup)
            manager._model_lock = RLock()
            manager._sequence_provider = None
            manager._history_cursor_providers = {}
            manager._sequence_resource_projection = KvResourceProjection
            # Keep the fixture's eight-slot pool. C32 cleanup includes requests
            # with views and empty requests, all sharing the original MM owner.
            held = None
            for index in range(32):
                request = client.begin_request(f'cleanup-{index}', 'session')
                if index < 8:
                    tensor = resources.create_output('out', request, (8,), torch.uint8, 'cpu')
                    tensor.fill_(index)
                    resources.finish_output('out', request, 'cpu')
                    if index == 0:
                        held = tensor
                    del tensor
            async def exercise():
                nonlocal held
                with patch('concurrent.futures.ThreadPoolExecutor.submit', side_effect=AssertionError('Python IO pool')):
                    results = await asyncio.gather(*(manager.finish_request_async(
                        f'cleanup-{index}', 'session') for index in range(32)), return_exceptions=True)
                    self.assertIsInstance(results[0], RuntimeError)
                    self.assertIn('live views', str(results[0]))
                    self.assertTrue(all(result['released'] for result in results[1:]))
                    self.assertIsNotNone(client.cleanup_request_id('cleanup-0', 'session'))
                    self.assertEqual(held.tolist(), [0] * 8)
                    held = None
                    self.assertTrue((await manager.finish_request_async('cleanup-0', 'session', cancel=True))['released'])
                    self.assertIsNone(client.cleanup_request_id('cleanup-0', 'session'))
            asyncio.run(asyncio.wait_for(exercise(), 15))
            resources.close_resources()
            self.assertEqual(harness.call(client, 'health')['tmp_used_bytes'], 0)


    def test_cancel_between_output_finish_and_reader_admission_keeps_cleanup_receipt(self):
        import torch
        with harness.fixture(configure=configure) as (control, config):
            interrupted = []

            def cancel_before_borrow(message):
                request = message.get("request", {})
                if message.get("method") == "tmp" and request.get("operation") == "borrow_tensors":
                    harness.call(control, "transfer", request=dict(
                        operation="cancel_request", owner=request["owner"], request=request["request"]))
                    interrupted.append(request["operation_id"])

            with harness.rpc_barrier_proxy(config["socket"], cancel_before_borrow) as socket_path:
                client = harness.native.Client(socket_path)
                try:
                    resources = adapter(client)
                    request = client.begin_request("cancel-reader-transition")
                    tensor = resources.create_output("out", request, (8,), torch.uint8, "cpu")
                    tensor.fill_(7)
                    with self.assertRaises(RuntimeError):
                        resources.finish_output("out", request, "cpu")
                    self.assertEqual(len(interrupted), 1)
                    del tensor
                    resources.release_tmp_cache(request)
                    resources.close_resources()
                    self.assertEqual(harness.call(control, "health")["tmp_used_bytes"], 0)
                finally:
                    client.close()

    def test_cancelled_output_export_traceback_does_not_pin_tmp_views(self):
        import asyncio
        import torch
        import weakref
        from omni_flow.data_flow.client.types import TensorReplicaSet
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            for asynchronous, replicated in ((False, False), (False, True), (True, False), (True, True)):
                with self.subTest(asynchronous=asynchronous, replicated=replicated):
                    request = client.begin_request(f"cancelled-export-{asynchronous}-{replicated}")
                    tensor = resources.create_output("out", request, (8,), torch.uint8, "cpu")
                    tensor.fill_(7)
                    reference = weakref.ref(tensor)
                    values = {"out": TensorReplicaSet([tensor], "replicas") if replicated else tensor}
                    client.cancel_request(request)
                    retained_error = None
                    try:
                        if asynchronous:
                            asyncio.run(resources.wrap_output_for_return_async(values))
                        else:
                            resources.wrap_output_for_return(values)
                    except RuntimeError as error:
                        retained_error = error
                    self.assertIsNotNone(retained_error)
                    self.assertIsNotNone(retained_error.__traceback__)
                    del values, tensor
                    # No GC or traceback clearing: retaining the error must not
                    # retain the adapter's borrowed output views.
                    self.assertIsNone(reference())
                    resources.release_tmp_cache(request)
                    self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            resources.close_resources()

    def test_native_cleanup_uses_actual_nondefault_cuda_stream_without_python_lookup(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        import torch
        from unittest.mock import patch
        from omni_flow.data_flow.client.manager import NativeDataFlowManager
        with harness.fixture(device=True, configure=configure) as (client, _):
            resources = adapter(client, device="cuda:0")
            manager = NativeDataFlowManager.__new__(NativeDataFlowManager)
            manager._native_client = client
            manager._sequence_cleanup = harness.native.NativeSequenceCleanup()
            binding = (str(Path(torch.__file__).parent / "lib/libtorch_cuda.so"), [0])
            manager._request_cleanup = harness.native.NativeRequestCleanup(resources._resources, manager._sequence_cleanup, binding)
            stream = torch.cuda.Stream()
            done = torch.cuda.Event()
            request = client.begin_request("native-stream-fence", "session")
            with torch.cuda.stream(stream):
                tensor = resources.create_output("out", request, (8,), torch.uint8, "cuda:0")
                torch.cuda._sleep(50_000_000)
                tensor.fill_(37)
                done.record(stream)
                del tensor
                with patch("torch.cuda.current_stream", side_effect=AssertionError("Python stream lookup")):
                    result = manager.finish_request("native-stream-fence", "session", cancel=True)
                self.assertTrue(result["released"])
                self.assertTrue(done.query(), "cleanup returned before the actual producer stream fence")
            resources.close_resources()
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def test_native_control_to_data_cleanup_preserves_cuda_fence(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        import asyncio
        import torch
        from unittest.mock import patch
        from omni_flow.control_flow import native as control_native
        from omni_flow.control_flow.sdk.protocol import RequestKey
        from omni_flow.data_flow.client.manager import NativeDataFlowManager
        from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, call_native
        control = control_native()
        with harness.fixture(device=True, configure=configure) as (client, _):
            resources = adapter(client, device="cuda:0")
            manager = NativeDataFlowManager.__new__(NativeDataFlowManager)
            manager.__dict__.update(vars(resources))
            manager._native_client = client
            manager._sequence_cleanup = harness.native.NativeSequenceCleanup()
            manager._request_cleanup = harness.native.NativeRequestCleanup(
                resources._resources, manager._sequence_cleanup, manager._cleanup_stream_binding)
            async def exercise():
                dispatch = CallbackDispatcher(asyncio.get_running_loop(), control.NativeDispatchPort,
                                              control.NativeCompletionPort)
                coordinator = control.RequestResourceCoordinator()
                lifecycle = control.RoleLifecycle(manager, coordinator, control.ActiveCancelInterfaces("worker"),
                                                  dispatch.port)
                try:
                    for nondefault in (False, True):
                        name = "abi-stream-" + str(nondefault)
                        request = client.begin_request(name, "session")
                        stream = torch.cuda.Stream() if nondefault else torch.cuda.default_stream()
                        done = torch.cuda.Event()
                        with torch.cuda.stream(stream):
                            tensor = resources.create_output("out", request, (8,), torch.uint8, "cuda:0")
                            torch.cuda._sleep(50_000_000)
                            tensor.fill_(37)
                            done.record(stream)
                            del tensor
                            with patch("torch.cuda.current_stream", side_effect=AssertionError("Python stream lookup")):
                                await asyncio.wait_for(call_native(lifecycle.release_request_async,
                                    control.NativeCompletionPort, request=RequestKey("session", name)), 10)
                                self.assertTrue(done.query(), "idle release skipped the producer fence")
                                await asyncio.wait_for(call_native(lifecycle.finalize_async,
                                    control.NativeCompletionPort, request=RequestKey("session", name), origin=False), 10)
                            self.assertTrue(done.query(), "cross-extension cleanup skipped the producer fence")
                            self.assertIsNone(client.cleanup_request_id(name, "session"))
                finally:
                    coordinator.close()
                    await dispatch.close()
            asyncio.run(exercise())
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            resources.close_resources()

    def test_failed_local_tmp_close_preserves_native_receipts_for_retry(self):
        import torch
        from omni_flow.data_flow.client.manager import NativeDataFlowManager
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("held-view", "session")
            tensor = resources.create_output("out", request, (8,), torch.uint8, "cpu")
            tensor.fill_(7)
            resources.finish_output("out", request, "cpu")
            manager = NativeDataFlowManager.__new__(NativeDataFlowManager)
            manager._native_client = client
            manager._sequence_cleanup = harness.native.NativeSequenceCleanup()
            manager._request_cleanup = harness.native.NativeRequestCleanup(resources._resources, manager._sequence_cleanup)
            def receipts():
                return harness.call(client, "transfer", request=dict(operation="poll_request",
                    owner=harness.owner(client), request=request))["operations"]
            before = receipts()
            self.assertTrue(before)
            # The real native cleanup must reject a still-exported tensor and
            # retain the original operation receipts for a later retry.
            # Retired Python cleanup overrides must fail at service binding;
            # they cannot replace the original native request's retry ledger.
            for name in ("prepare_request_release", "release_tmp_cache"):
                setattr(manager, name, lambda *a, **k: None)
                with self.assertRaisesRegex(TypeError, "native Rust lifecycle binding"):
                    manager.native_cleanup_service()
                delattr(manager, name)
                self.assertEqual(client.cleanup_request_id("held-view", "session"), request)
            # The real exported tensor supplies the native live-view failure.
            # No Python release hook injects or acknowledges its IO outcome.
            with self.assertRaisesRegex(RuntimeError, "live views"):
                asyncio.run(manager.finish_request_async("held-view", "session"))
            self.assertEqual(client.cleanup_request_id("held-view", "session"), request)
            after = receipts()
            self.assertEqual([r["operation"] for r in after], [r["operation"] for r in before])
            self.assertTrue(all(r["status"]["state"] == "cancel_requested" for r in after))
            self.assertEqual(tensor.tolist(), [7] * 8)
            del tensor
            gc.collect()
            self.assertTrue(asyncio.run(manager.finish_request_async("held-view", "session", cancel=True))["released"])
            self.assertIsNone(client.cleanup_request_id("held-view", "session"))
            resources.close_resources()


    def test_external_reader_batch_preserves_distinct_consumers_and_partial_failure(self):
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("reader-batch")
            bundle = resources.prepare_external_outputs(request, None, ["part"],
                       [{"dtype": "u8", "shape": [32]}])
            writer = client.attach_owned_grant(json.dumps(bundle["capability"]), host=True)
            writer.authorize_pool_access()
            writer.close()
            import asyncio
            from omni_flow.utils.native_runtime.calls import native_call, run_async
            def prepare():
                return (yield native_call(resources._resources, "prepare_external_readers_batch",
                    bundles_json=json.dumps([bundle] * 6)))
            readers = json.loads(asyncio.run(run_async(prepare(), harness.native)))
            self.assertEqual(len({reader["operation"] for reader in readers}), 6)
            for reader in readers:
                grant = client.attach_owned_grant(json.dumps(reader["capability"]), host=True, read_only=True)
                grant.authorize_pool_access()
                grant.close()
            self.assertEqual(resources._resources.release_external_outputs_batch(json.dumps(readers)), [])
            # One source passes identity/readiness but cannot resolve its names.
            # Newly created sibling readers must be cancelled and retired.
            bad = dict(bundle, names=["missing-tensor"])
            with self.assertRaisesRegex(Exception, "external reader batch"):
                resources._resources.prepare_external_readers_batch(json.dumps([bundle, bad, bundle]))
            # A different request is a separate atomic batch. Its failure must
            # still drain readers created successfully for the first request.
            other_request = client.begin_request("reader-batch-other")
            other = resources.prepare_external_outputs(other_request, None, ["other"],
                    [{"dtype": "u8", "shape": [32]}])
            other_writer = client.attach_owned_grant(json.dumps(other["capability"]), host=True)
            other_writer.authorize_pool_access()
            other_writer.close()
            with self.assertRaisesRegex(Exception, "external reader batch"):
                resources._resources.prepare_external_readers_batch(json.dumps(
                    [bundle, dict(other, names=["missing-tensor"]), bundle]))
            resources.release_external_outputs(other)
            client.end_request_named("reader-batch-other")
            resources.release_external_outputs(bundle)
            client.end_request_named("reader-batch")
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            resources.close_resources()

    def test_external_reader_wire_batch_is_atomic_replayable_and_keeps_independent_fences(self):
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("reader-atomic", "reader-atomic")
            bundle = resources.prepare_external_outputs(request, None, ["part"],
                       [{"dtype": "u8", "shape": [32]}])
            writer = client.attach_owned_grant(json.dumps(bundle["capability"]), host=True)
            writer.authorize_pool_access()
            writer.close()
            # Join the producer through the existing native observer first.
            resources._resources.await_external_outputs(json.dumps(bundle))
            owner = bundle["owner"]
            def operations():
                return harness.call(client, "transfer", request=dict(operation="poll_request",
                    owner=owner, request=request))["operations"]
            before = {row["operation"] for row in operations()}
            def submit(items):
                return harness.call(client, "tmp", request=dict(operation="borrow_tensors_batch",
                    owner=owner, request=request, pool="cpu", items=items))
            items = [[100001, bundle["names"]], [100002, ["missing-tensor"]]]
            with self.assertRaises(Exception):
                submit(items)
            self.assertEqual({row["operation"] for row in operations()}, before)
            items[1][1] = bundle["names"]
            submit(items)
            submit(items)
            self.assertEqual({row["operation"] for row in operations()}, before | {100001, 100002})
            grants = []
            for operation, _ in items:
                cap = dict(bundle["capability"], operation=operation)
                grants.append(client.attach_owned_grant(json.dumps(cap), host=True, read_only=True))
            grants[0].authorize_pool_access()
            grants[0].close()
            grants[1].authorize_pool_access()
            self.assertGreater(harness.call(client, "health")["tmp_used_bytes"], 0)
            grants[1].close()
            readers = [dict(bundle, operation=operation, read_only=True,
                capability=dict(bundle["capability"], operation=operation)) for operation, _ in items]
            self.assertEqual(resources._resources.release_external_outputs_batch(json.dumps(readers)), [])
            resources.release_external_outputs(bundle)
            client.end_request_named("reader-atomic", "reader-atomic")
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            resources.close_resources()

    def test_external_batch_release_drains_successes_after_invalid_sibling(self):
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("batch-release")
            bundles = [resources.prepare_external_outputs(request, None, [f"part-{i}"],
                       [{"dtype": "u8", "shape": [32]}]) for i in range(6)]
            bad = dict(bundles[0], owner=dict(bundles[0]["owner"], id=bundles[0]["owner"]["id"] + 100))
            failures = resources._resources.release_external_outputs_batch(json.dumps([bad, *bundles]))
            self.assertEqual(len(failures), 1)
            self.assertIsInstance(failures[0], ValueError)
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            self.assertEqual(resources._resources.release_external_outputs_batch(json.dumps(bundles)), [])
            client.end_request_named("batch-release")
            resources.close_resources()

    def test_batched_attach_does_not_reject_large_tp_manifest_before_rank_filter(self):
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("batch-attach-large-tp")
            bundle = resources.prepare_external_outputs(request, None, ["part"],
                     [{"dtype": "u8", "shape": [32]}])
            capability = bundle["capability"]
            remote_rank = dict(capability, participant=dict(capability["participant"], rank=1))
            results = client.attach_owned_grants(json.dumps([remote_rank] * 4096 + [capability]),
                                                 rank=0, host=True)
            self.assertEqual(len(results), 1)
            results[0].authorize_pool_access()
            results[0].close()
            resources.release_external_outputs(bundle)
            client.end_request_named("batch-attach-large-tp")
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            resources.close_resources()

    def test_grant_batch_keeps_all_owners_after_partial_close_failure(self):
        self._check_test_grant_batch_keeps_all_owners_after_partial_close_failure(False)

    def test_grant_batch_keeps_all_owners_after_partial_close_failure_async(self):
        self._check_test_grant_batch_keeps_all_owners_after_partial_close_failure(True)

    def test_forward_access_batch_close_keeps_all_owners_after_partial_failure(self):
        self._check_test_grant_batch_keeps_all_owners_after_partial_close_failure("adapter")

    def _check_test_grant_batch_keeps_all_owners_after_partial_close_failure(self, asynchronous):
        import torch
        import asyncio
        from omni_flow.utils.native_runtime.asyncio import call_native
        def invoke(batch, method, **kwargs):
            if asynchronous == "adapter" and method == "close":
                from omni_flow.data_flow.client.forward import NativeForwardAccess
                access = object.__new__(NativeForwardAccess)
                access._batch = batch
                try:
                    asyncio.run(access.close_async())
                except Exception as error:
                    self.assertIn("views are still alive", str(error))
                    return [error]
                return []
            if asynchronous:
                return asyncio.run(call_native(getattr(batch, method + "_async"),
                    harness.native.NativeCompletionPort, **kwargs))
            return getattr(batch, method)(**kwargs)
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("batch-physical-owners")
            bundles = [resources.prepare_external_outputs(request, None, [f"part-{i}"],
                       [{"dtype": "u8", "shape": [32]}]) for i in range(2)]
            grants = client.attach_owned_grants(json.dumps([b["capability"] for b in bundles]),
                                                rank=0, host=True)
            batch = client.grant_batch(grants)
            self.assertEqual(batch.authorize(), [])
            tensor = torch.utils.dlpack.from_dlpack(grants[0].dlpack(0, json.dumps({"dtype":"u8", "shape":[32]})))
            errors = invoke(batch, "close")
            self.assertEqual(len(errors), 1)
            self.assertFalse(grants[0].closed)
            self.assertTrue(grants[1].closed)
            self.assertFalse(batch.poll())
            del tensor
            gc.collect()
            self.assertEqual(invoke(batch, "close"), [])
            self.assertEqual(invoke(batch, "wait_completion"), [])
            self.assertTrue(batch.poll())
            self.assertEqual(len(batch.authorize()), 2)
            for bundle in bundles:
                resources.release_external_outputs(bundle)
            client.end_request_named("batch-physical-owners")
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            resources.close_resources()

    def test_workspace_preparation_batch_validates_before_attach_and_retains_partial_success(self):
        import asyncio
        from omni_flow.utils.native_runtime.asyncio import call_native
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("workspace-preparation-batch")
            bundles = [resources.prepare_external_outputs(request, None, [f"part-{i}"],
                       [{"dtype": "u8", "shape": [32]}]) for i in range(2)]
            wires = [json.dumps([bundle["capability"]]) for bundle in bundles]
            invalid = dict(bundles[1]["capability"], operation=2**64-1)
            bad_wire = json.dumps([invalid])
            port = harness.native.NativeCompletionPort
            async def scenario():
                # Local validation must not consume the first valid grant.
                with self.assertRaisesRegex(ValueError, "host forward"):
                    await call_native(client.prepare_workspace_grants_batch_async, port,
                        bindings=[(wires[0], 0, True, 0, False), (wires[1], 0, True, 1, False)])
                with self.assertRaises(Exception):
                    await asyncio.wait_for(call_native(client.prepare_workspace_grants_batch_async, port,
                        bindings=[(wires[0], 0, True, 0, False), (bad_wire, 0, True, 0, False)]), 3)
                # A remote sibling failure must not discard a successful
                # import or leave its prepare exclusion permanently held.
                claim = client.claim_workspace_grant(json.dumps(bundles[0]["capability"]),
                    ordinal=0, host=True, stream=0)
                self.assertIsNotNone(claim.grant)
                claim.finish()
                for wire in [wires[0], bad_wire]:
                    await call_native(client.finish_workspace_grants_async, port, capabilities=wire)
                await call_native(client.prepare_workspace_grants_batch_async, port,
                    bindings=[(wires[1], 0, True, 0, False)])
                await call_native(client.finish_workspace_grants_async, port, capabilities=wires[1])
            asyncio.run(scenario())
            for bundle in bundles:
                resources.release_external_outputs(bundle)
            client.end_request_named("workspace-preparation-batch")
            resources.close_resources()
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def test_batched_native_attach_drains_success_before_partial_failure(self):
        from omni_flow.data_flow.client.forward import NativeForwardAccess
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("batch-attach-partial")
            bundles = [resources.prepare_external_outputs(request, None, [f"part-{i}"],
                       [{"dtype": "u8", "shape": [32]}]) for i in range(2)]
            capabilities = [bundle["capability"] for bundle in bundles]
            capabilities[1] = dict(capabilities[1], operation=2**63)
            with self.assertRaises(Exception):
                NativeForwardAccess.from_capabilities(client, capabilities, device="cpu", rank=0)
            for bundle in bundles:
                resources.release_external_outputs(bundle)
            client.end_request_named("batch-attach-partial", cancel=True)
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            resources.close_resources()

    def test_control_batch_handoff_keeps_member_views_after_batch_finish(self):
        from omni_flow.control_flow import native as control_native
        from omni_flow.control_flow.sdk.protocol import RequestKey
        from omni_flow.control_flow.sdk.batching import DynamicBatchingManager
        from omni_flow.data_flow.client.manager import NativeDataFlowManager
        from omni_flow.utils.native_runtime import asyncio as bridge
        from omni_flow.data_flow.client.types import AllocationInfo
        from native_service_probe import calls
        import torch
        from unittest.mock import patch

        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client, model="batch-handoff")
            manager = NativeDataFlowManager.__new__(NativeDataFlowManager)
            manager.__dict__.update(vars(resources))
            manager._native_client = client
            manager._resource_request_resolver = manager.resolve_request
            manager._sequence_cleanup = harness.native.NativeSequenceCleanup()
            manager._request_cleanup = harness.native.NativeRequestCleanup(resources._resources, manager._sequence_cleanup)
            manager._cleanup_stream_binding = None
            members = [RequestKey("session", f"member-{i}") for i in range(2)]
            for member in members:
                client.begin_request(member.gc_id, member.session_id)

            async def scenario():
                loop = asyncio.get_running_loop()
                dispatcher = bridge.CallbackDispatcher(loop, control_native().NativeDispatchPort,
                                                       control_native().NativeCompletionPort)
                owners = control_native().RequestResourceCoordinator()

                async def run(interface, produce):
                    batch = DynamicBatchingManager(interface, produce, max_batch_size=2,
                        max_wait_ms=100, loop=loop,
                        native_resources=(*manager.native_batch_resources(), owners, dispatcher.port, interface),
                        batch_request_arg=True)
                    try:
                        # Publication and batch result decoding must never
                        # reconstruct Python AllocationInfo/dataclasses DTOs.
                        with patch.object(AllocationInfo, "__init__", side_effect=AssertionError("DTO reconstruction")), \
                             patch("dataclasses.replace", side_effect=AssertionError("DTO replacement")):
                            capsules = await asyncio.gather(*(batch.enqueue_request(member,
                                SimpleNamespace(request_key=member), {}, loop) for member in members))
                            replies = [json.loads(calls(capsule, [b"omni.graph-output/v1"])[0]) for capsule in capsules]
                        self.assertTrue(all(reply["status"] == "ok" for reply in replies), replies)
                        return [reply["fields"] for reply in replies]
                    finally:
                        await batch.close()

                async def produce(batch, batch_rid):
                    tensor = await manager.create_output_async("shared", batch_rid, (6,), torch.float32, "cpu")
                    tensor.copy_(torch.arange(6, dtype=torch.float32))
                    return {key: {"slice": tensor[i:i+3]} for i, key in enumerate(batch)}

                frames = await run("encode", produce)
                for i, (member, frame) in enumerate(zip(members, frames)):
                    item = frame["slice"][0]["value"]
                    self.assertEqual(item["source"]["request"], client.resolve_request(member.gc_id, member.session_id))
                    actual = (await manager.get_real_tensor_async({"slice": AllocationInfo.from_json(item)}))["slice"]
                    self.assertEqual(actual.tolist(), [float(i+j) for j in range(3)])
                    del actual

                async def streaming(batch, batch_rid):
                    tensor = await manager.create_output_async("stream", batch_rid, (6,), torch.float32, "cpu")
                    tensor.copy_(torch.arange(6, dtype=torch.float32))
                    for offset in (0, 1):
                        yield {key: {"slice": tensor[offset:offset+3]} for key in batch}

                frames = await run("stream", streaming)
                for frame in frames:
                    self.assertEqual(len(frame["slice"]), 2)
                    for index, wrapped in enumerate(frame["slice"]):
                        actual = (await manager.get_real_tensor_async({"slice": AllocationInfo.from_json(wrapped["value"])}))["slice"]
                        self.assertEqual(actual.tolist(), [float(index+j) for j in range(3)])
                        del actual
                self.assertEqual(owners.quarantined_count, 0)

                # Cancellation only settles the public observer. Sixteen
                # close observers still share this callback's real completion.
                started, release, ended = threading.Event(), threading.Event(), threading.Event()
                async def delayed(batch, batch_rid):
                    tensor = await manager.create_output_async("pending", batch_rid, (3,), torch.float32, "cpu")
                    tensor.fill_(5)
                    started.set()
                    try:
                        while not release.is_set():
                            await asyncio.sleep(0.001)
                        return {key: {"slice": tensor} for key in batch}
                    finally:
                        ended.set()
                cancelled = DynamicBatchingManager("cancel", delayed, max_batch_size=1,
                    max_wait_ms=0, loop=loop,
                    native_resources=(*manager.native_batch_resources(), owners, dispatcher.port, "cancel"),
                    batch_request_arg=True)
                pending = cancelled.enqueue_request(members[0], SimpleNamespace(request_key=members[0]), {}, loop)
                async def wait_started():
                    while not started.is_set():
                        await asyncio.sleep(0.001)
                await asyncio.wait_for(wait_started(), 3)
                cancelled.cancel_request(members[0])
                with self.assertRaises(asyncio.CancelledError):
                    await pending
                closers = [asyncio.create_task(cancelled.close()) for _ in range(16)]
                await asyncio.sleep(0.01)
                self.assertFalse(any(close.done() for close in closers))
                self.assertFalse(ended.is_set())
                try:
                    closers[0].cancel()
                    await asyncio.sleep(0.01)
                    # close is an owned physical barrier: observer cancellation
                    # propagates only after the original business body drains.
                    self.assertFalse(any(close.done() for close in closers))
                    self.assertFalse(ended.is_set())
                finally:
                    release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(closers[0], 3)
                await asyncio.wait_for(asyncio.gather(*closers[1:]), 3)
                self.assertTrue(ended.is_set())
                await cancelled.close()

                # A publication failure retains the original batch receipt,
                # marks members in the original coordinator, and close retries
                # the real native cleanup rather than returning an idle ACK.
                failed_names = []
                async def invalid_publication(batch, batch_rid):
                    failed_names.append(batch_rid)
                    tensor = await manager.create_output_async("real", batch_rid, (3,), torch.float32, "cpu")
                    tensor.fill_(1)
                    request, _, address, offset = tensor.__data_flow_v2_output_binding__
                    tensor.__data_flow_v2_output_binding__ = (request, "missing-output", address, offset)
                    return {key: {"slice": tensor} for key in batch}
                failed = DynamicBatchingManager("failure", invalid_publication, max_batch_size=2,
                    max_wait_ms=100, loop=loop,
                    native_resources=(*manager.native_batch_resources(), owners, dispatcher.port, "failure"),
                    batch_request_arg=True)
                replies = await asyncio.gather(*(failed.enqueue_request(member,
                    SimpleNamespace(request_key=member), {}, loop) for member in members), return_exceptions=True)
                self.assertTrue(all(isinstance(reply, BaseException) for reply in replies), replies)
                self.assertTrue(all("handoff" in str(reply) for reply in replies), replies)
                self.assertEqual(owners.quarantined_count, 2)
                await failed.close()
                for name in failed_names:
                    with self.assertRaises(harness.native.NativeNotFound):
                        client.resolve_request(name)
                await dispatcher.close()
                owners.close()

            asyncio.run(scenario())
            for member in members:
                manager.release_tmp_cache(member.gc_id, member.session_id)
                client.end_request_named(member.gc_id, member.session_id)
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            resources.close_resources()

    def test_batch_attach_failure_attempts_every_successful_grant_cleanup(self):
        from omni_flow.data_flow.client.forward import NativeForwardAccess
        from omni_flow.data_flow.client.forward.external import grant_tensor
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("forward-cleanup-failure")
            spec = {"dtype": "u8", "shape": [32]}
            bundles = [resources.prepare_external_outputs(request, None, [f"part-{i}"],
                       [spec]) for i in range(2)]
            grants = [client.attach_owned_grant(json.dumps(b["capability"]),
                      ordinal=0, host=True) for b in bundles]
            # A real exported tensor prevents physical close of the first grant.
            view = grant_tensor(grants[0], 0, spec)
            with self.assertRaises(BaseExceptionGroup) as raised:
                NativeForwardAccess.from_grants(client,
                    [grants[0], ValueError("second attach failed"), grants[1]],
                    device="cpu", rank=0)
            self.assertEqual([type(e) for e in raised.exception.exceptions], [ValueError, harness.native.NativeBusy])
            self.assertIn("tensor views", str(raised.exception.exceptions[1]))
            self.assertFalse(grants[0].poll())
            self.assertTrue(grants[1].poll())
            del view
            grants[0].close()
            for bundle in bundles:
                resources.release_external_outputs(bundle)
            client.end_request_named("forward-cleanup-failure", cancel=True)
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            resources.close_resources()

    def test_multiple_authorization_errors_keep_first_type_and_confirmed_cleanup(self):
        from omni_flow.data_flow.client.forward import NativeForwardAccess
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("forward-authorization-errors")
            bundles = [resources.prepare_external_outputs(request, None, [f"part-{i}"],
                       [{"dtype": "u8", "shape": [32]}]) for i in range(3)]
            grants = [client.attach_owned_grant(json.dumps(b["capability"]),
                      ordinal=0, host=True) for b in bundles]
            for grant in grants[:2]:
                grant.close()
            with self.assertRaisesRegex(RuntimeError, "no longer permits pool access") as raised:
                NativeForwardAccess.from_grants(client, grants, device="cpu", rank=0)
            self.assertIsInstance(raised.exception.__cause__, BaseExceptionGroup)
            self.assertEqual(len(raised.exception.__cause__.exceptions), 1)
            self.assertIn("no longer permits pool access", str(raised.exception.__cause__.exceptions[0]))
            self.assertTrue(all(grant.poll() for grant in grants))
            for bundle in bundles:
                resources.release_external_outputs(bundle)
            client.end_request_named("forward-authorization-errors", cancel=True)
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            resources.close_resources()

    def test_partial_forward_capability_attach_failure_drains_native_transaction(self):
        from omni_flow.data_flow.client.forward import NativeForwardAccess
        for encode in (list, tuple, json.dumps):
            with self.subTest(encoding=encode.__name__), harness.fixture(configure=configure) as (client, _):
                resources = adapter(client)
                request = client.begin_request("forward-invalid-authority")
                bundles = [resources.prepare_external_outputs(request, None, [f"part-{i}"],
                           [{"dtype": "u8", "shape": [32]}]) for i in range(3)]
                capabilities = [dict(b["capability"]) for b in bundles]
                # Structurally valid input reaches native attach; the daemon rejects
                # the foreign operation while the other components can attach.
                capabilities[1]["operation"] += 1000000
                with self.assertRaises(Exception) as raised:
                    NativeForwardAccess.from_capabilities(client, encode(capabilities), device="cpu", rank=0)
                self.assertNotIsInstance(raised.exception, (TypeError, BaseExceptionGroup))
                for bundle in bundles:
                    resources.release_external_outputs(bundle)
                client.end_request_named("forward-invalid-authority", cancel=True)
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
                resources.close_resources()


    def test_partial_forward_attach_error_drains_real_host_grant(self):
        from omni_flow.data_flow.client.forward import NativeForwardAccess
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("partial-forward-error")
            bundles = [resources.prepare_external_outputs(request, None, [f"part-{i}"],
                       [{"dtype": "u8", "shape": [32]}]) for i in range(2)]
            grants = [client.attach_owned_grant(json.dumps(b["capability"]),
                      ordinal=0, host=True) for b in bundles]
            # The native adoption API accepts failures from a batch attach;
            # original grants must be drained even when another row failed.
            with self.assertRaisesRegex(ValueError, "invalid second capability"):
                NativeForwardAccess.from_grants(client,
                    [grants[0], ValueError("invalid second capability"), grants[1]],
                    device="cpu", rank=0)
            self.assertTrue(all(grant.poll() for grant in grants))
            for bundle in bundles:
                resources.release_external_outputs(bundle)
            client.end_request_named("partial-forward-error", cancel=True)
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            resources.close_resources()

    def test_partial_forward_attach_cancellation_drains_real_host_grant(self):
        from omni_flow.data_flow.client.forward import NativeForwardAccess
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("partial-forward")
            bundles = [resources.prepare_external_outputs(request, None, [f"part-{i}"],
                       [{"dtype": "u8", "shape": [32]}]) for i in range(2)]
            grants = [client.attach_owned_grant(json.dumps(b["capability"]),
                      ordinal=0, host=True) for b in bundles]
            client.cancel_request(request)
            with self.assertRaises(harness.native.NativeCancelled):
                NativeForwardAccess.from_grants(client,
                    [grants[0], harness.native.NativeCancelled("cancel between component attachments"), grants[1]],
                    device="cpu", rank=0)
            self.assertTrue(all(grant.poll() for grant in grants))
            for bundle in bundles:
                resources.release_external_outputs(bundle)
            client.end_request_named("partial-forward", cancel=True)
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            resources.close_resources()

    def test_streaming_tmp_600_create_copy_release_cycles_keep_original_scope(self):
        self._streaming_tmp_cycles(1)

    def test_streaming_tmp_eight_interleaved_requests_600_cycles_each(self):
        self._streaming_tmp_cycles(8)

    def _streaming_tmp_cycles(self, request_count):
        import torch
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            requests = [(f"long-stream-{i}", client.begin_request(f"long-stream-{i}")) for i in range(request_count)]
            for iteration in range(600):
                for name, request in requests:
                    source = resources.create_output("token", request, (1,), torch.int64, "cpu")
                    source.fill_(iteration)
                    if iteration == 0:
                        with self.assertRaisesRegex(RuntimeError, "live views"):
                            resources.release_tmp_cache(request)
                        operations = harness.call(client, "transfer", request=dict(
                            operation="poll_request", owner=harness.owner(client), request=request))["operations"]
                        with self.assertRaises(RuntimeError):
                            harness.call(client, "tmp", request=dict(operation="retire_operations",
                                owner=harness.owner(client), request=request,
                                operations=[operations[0]["operation"]]))
                    metadata = resources.wrap_output_for_return({"token": source})
                    if iteration == 0:
                        readers = harness.call(client, "transfer", request=dict(
                            operation="poll_request", owner=harness.owner(client), request=request))["operations"]
                        with self.assertRaises(RuntimeError):
                            harness.call(client, "tmp", request=dict(operation="retire_operations",
                                owner=harness.owner(client), request=request,
                                operations=[readers[0]["operation"]]))
                    copied = resources.copy_output_to_input(request, None, metadata)
                    result = asyncio.run(resources.get_real_tensor_async(copied))["token"]
                    self.assertEqual(result.item(), iteration)
                    del result, source
                    resources.release_tmp_cache(request)
                    self.assertEqual(client.resolve_request(name), request)
                    if iteration % 100 == 0:
                        operations = harness.call(client, "transfer", request=dict(
                            operation="poll_request", owner=harness.owner(client), request=request))["operations"]
                        self.assertLessEqual(len(operations), 2)
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            for name, _ in requests:
                client.end_request_named(name)
            resources.close_resources()

    def test_loader_sigkill_retries_loading_without_resetting_ready(self):
        import torch
        context = multiprocessing.get_context("spawn")
        with harness.fixture(configure=configure) as (client, config):
            result = context.Queue()
            process = context.Process(target=_abandoned_weight_loader,
                args=(harness.native.__file__, config["socket"], result))
            process.start()
            try:
                self.assertTrue(result.get(timeout=30))
                os.kill(process.pid, signal.SIGKILL)
                process.join(5)
                self.assertEqual(process.exitcode, -signal.SIGKILL)
                resources = adapter(client, model="loader-death")
                resources.acquire_device_load_lock("cpu", "replacement", poll_timeout=5)
                ready, load_ready = resources.alloc_shared_weight("ready", (4,), torch.float32, "cpu")
                self.assertFalse(load_ready)
                self.assertEqual(ready.tolist(), [19.] * 4)
                replacement, load_replacement = resources.alloc_shared_weight("unfinished", (4,), torch.float32, "cpu")
                self.assertTrue(load_replacement)
                replacement.fill_(23)
                resources.mark_shared_weight_loaded("unfinished", "cpu")
                self.assertEqual(replacement.tolist(), [23.] * 4)
                self.assertEqual(ready.tolist(), [19.] * 4)
                resources.release_device_load_lock("cpu", "replacement")
                del ready, replacement
                gc.collect()
                resources.close_resources()
            finally:
                if process.is_alive():
                    process.terminate()
                    process.join(5)

    def test_ready_weight_survives_loader_process_exit_and_reuses_one_span(self):
        context = multiprocessing.get_context("spawn")
        with harness.fixture(configure=configure) as (client, config):
            result = context.Queue()
            usage = []
            for loader in (True, False, False):
                process = context.Process(target=_weight_role,
                    args=(harness.native.__file__, config["socket"], result, loader))
                process.start()
                try:
                    loaded, values = result.get(timeout=30)
                    self.assertEqual(loaded, loader)
                    self.assertEqual(values, list(range(17)))
                    process.join(30)
                    self.assertEqual(process.exitcode, 0)
                    usage.append(harness.call(client, "health")["weight_used_bytes"])
                finally:
                    if process.is_alive():
                        process.terminate()
                        process.join(5)
            self.assertGreater(usage[0], 0)
            self.assertEqual(usage, [usage[0]] * 3)

    def test_native_external_forward_packet_strides_dtype_consumers_and_exception(self):
        import torch
        from omni_flow.data_flow.client.forward.external import (
            NativeForwardPacket, NativeTensorSession, resolve_values, resolve_tensor)
        from omni_flow.data_flow.client.resources import _DTYPES
        def frame_config(config):
            configure(config)
            config["pools"][0]["slots"] = 64
        with harness.fixture(configure=frame_config) as (client, config):
            resources = adapter(client)
            resources._native_client = client
            request = client.begin_request("frame")
            worker = harness.native.Client(config["socket"])
            source = torch.arange(12, dtype=torch.float32).reshape(3, 4)[:, ::2]
            typed = {name: torch.tensor([1, 2]).to(dtype) for dtype, name in _DTYPES.items()}
            values = dict(input=source, nested=dict(mask=torch.tensor([True, False, True]),
                         ids=torch.tensor([17, 91], dtype=torch.int64), scalar="preserved"), typed=typed,
                         expanded=torch.tensor([2.0]).expand(3))
            packet = asyncio.run(NativeForwardPacket.create_async((resources, request), values, ("cpu", "cpu"),
                                         source.shape, source.dtype, "cpu"))
            outer = self
            class Endpoint:
                @classmethod
                @native_tensor_endpoint(resolve_context=lambda _: (worker, "cpu"))
                def run(cls, rank, fail=False, *, native_completion_scope):
                    received = resolve_values(packet.values, consumer_index=rank)
                    outer.assertEqual(received["input"].stride(), source.stride())
                    outer.assertEqual(received["input"].tolist(), source.tolist())
                    outer.assertEqual(received["expanded"].stride(), (0,))
                    outer.assertEqual(received["expanded"].tolist(), [2.0] * 3)
                    outer.assertEqual(received["nested"]["mask"].dtype, torch.bool)
                    outer.assertEqual(received["nested"]["ids"].tolist(), [17, 91])
                    outer.assertEqual(received["nested"]["scalar"], "preserved")
                    for name, original in typed.items():
                        outer.assertEqual(received["typed"][name].dtype, original.dtype)
                        outer.assertEqual(received["typed"][name].float().tolist(), original.float().tolist())
                    if rank == 0:
                        out = resolve_tensor(packet.output_meta)
                        out.copy_(received["input"] + 3)
                    if fail:
                        raise RuntimeError("forward failure after actual read")
            async def complete_endpoint(rank, fail=False):
                from omni_flow.utils.native_runtime.asyncio import call_native
                from omni_flow.utils.native_runtime.calls import run_async
                session = NativeTensorSession(worker, "cpu")
                await run_async(session.prepare_steps(
                    [packet.values, packet.output_meta] if rank == 0 else packet.values,
                    consumer_index=rank), harness.native)
                receipt = Endpoint.run(rank, fail=fail, native_tensor_session=session)
                return await call_native(receipt.wait_async, harness.native.NativeCompletionPort)
            asyncio.run(complete_endpoint(0))
            with self.assertRaisesRegex(RuntimeError, "forward failure after actual read"):
                asyncio.run(complete_endpoint(1, fail=True))
            result = packet.result("cpu")
            self.assertEqual(result.tolist(), (source + 3).tolist())
            packet.close()
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            self.assertEqual(client.resolve_request("frame"), request)
            client.end_request_named("frame")
            worker.close()
            resources.close_resources()

    def test_native_input_only_packet_independent_consumers(self):
        import torch
        from omni_flow.data_flow.client.forward.external import NativeForwardPacket
        with harness.fixture(configure=configure) as (client, config):
            resources = adapter(client)
            resources._native_client = client
            request = client.begin_request("inputs-only")
            worker = harness.native.Client(config["socket"])
            source = torch.arange(12).reshape(3, 4)[:, ::2]
            packet = asyncio.run(NativeForwardPacket.create_async((resources, request), {"emb": source}, ["cpu", "cpu"]))
            self.assertIsNone(packet.output)
            first, first_held = prepared_input_views(worker, packet.values, 0)
            second, second_held = prepared_input_views(worker, packet.values, 1)
            self.assertEqual(first["emb"].tolist(), source.tolist())
            self.assertEqual(second["emb"].tolist(), source.tolist())
            close_input_views(worker, first_held)
            self.assertEqual(second["emb"].tolist(), source.tolist())
            close_input_views(worker, second_held)
            packet.close()
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            client.end_request_named("inputs-only")
            worker.close()
            resources.close_resources()

    def _prepared_input_packet_reuses_allocation(self, device):
        import asyncio
        import torch
        from omni_flow.data_flow.client.forward.external import NativeForwardPacket
        with harness.fixture(device=device.startswith("cuda"), configure=configure) as (client, config):
            resources = adapter(client, device=device)
            resources._native_client = client
            request = client.begin_request("prepared-input")
            worker = harness.native.Client(config["socket"])
            source = asyncio.run(resources.create_outputs_async([dict(param_name="source", req_id=request,
                shape=(8,), dtype=torch.int32, device=device)]))[0]
            source.copy_(torch.arange(8, dtype=torch.int32, device=device))
            subview = source[1::2]
            subview.__data_flow_v2_resource__ = source.__data_flow_v2_resource__
            before = harness.call(client, "health")["tmp_used_bytes"]
            packet = asyncio.run(NativeForwardPacket.create_async((resources, request),
                {"full": source, "slice": subview}, [device, device]))
            self.assertEqual(packet.bundles, [])
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], before)
            first, first_held = prepared_input_views(worker, packet.values, 0)
            second, second_held = prepared_input_views(worker, packet.values, 1)
            self.assertEqual(first["full"].tolist(), list(range(8)))
            self.assertEqual(first["slice"].tolist(), [1, 3, 5, 7])
            close_input_views(worker, first_held)
            self.assertEqual(second["slice"].tolist(), [1, 3, 5, 7])
            close_input_views(worker, second_held)
            asyncio.run(packet.close_async())
            # Consumer retirement cannot release the producer's original name.
            self.assertEqual(source.tolist(), list(range(8)))
            del subview, source
            asyncio.run(resources.release_tmp_cache_async(request))
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            client.end_request_named("prepared-input")
            worker.close()
            resources.close_resources()

    def test_prepared_input_packet_reuses_host_allocation_and_strided_subviews(self):
        self._prepared_input_packet_reuses_allocation("cpu")

    def test_prepared_input_packet_reuses_cuda_allocation_and_physical_fences(self):
        if not harness.cuda:
            self.skipTest("requires --cuda")
        self._prepared_input_packet_reuses_allocation("cuda:0")

    def test_native_packet_drops_source_views_without_cyclic_gc(self):
        import torch
        from omni_flow.data_flow.client.forward.external import NativeForwardPacket
        with harness.fixture(configure=configure) as (client, config):
            resources = adapter(client)
            resources._native_client = client
            request = client.begin_request("no-gc-source")
            source = resources.create_output("source", request, (4,), torch.int64, "cpu")
            source.copy_(torch.arange(4))
            enabled = gc.isenabled()
            gc.disable()
            try:
                packet = asyncio.run(NativeForwardPacket.create_async((resources, request), {"ids": source}, ["cpu"]))
                del source
                resources.release_tmp_cache(request)
                values, held = prepared_input_views(client, packet.values, 0)
                self.assertEqual(values["ids"].tolist(), [0, 1, 2, 3])
                close_input_views(client, held)
                packet.close()
            finally:
                if enabled:
                    gc.enable()
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            client.end_request_named("no-gc-source")
            resources.close_resources()

    def test_native_stream_output_callbacks_and_parent_cancel(self):
        import torch
        import asyncio
        from omni_flow.utils.native_runtime.calls import run_async, native_call
        from omni_flow.data_flow.client.forward import stream
        # Cold backend imports are setup, outside the bounded lifecycle scenario.
        from omni_flow.compute_flow.llm.backends.sglang.request_bridge import merge_callback_outputs
        with harness.fixture(configure=configure) as (client, config):
            resources = adapter(client)
            resources._native_client = client
            worker = harness.native.Client(config["socket"])
            async def scenario():
                request = client.begin_request("stream-output")
                targets = await run_async(stream.prepare_output_tensors_steps(resources,
                    request, None, [("codes", torch.int64, (2,)), ("emb", torch.float32, (3,))], 7, 1), harness.native)
                authority = stream.export_stream(resources, request, targets)
                info = {}
                values = await run_async(stream.prepare_compute_buffers_steps(
                    SimpleNamespace(_native_client=worker), authority, 0, info), harness.native)
                values["codes"].copy_(torch.arange(14).reshape(7, 2))
                values["emb"].fill_(3.5)
                packets = stream.publish_rows_batch(None, [(authority, {}, 0, 3), (authority, {}, 3, 7)])
                callbacks = [{"output_extra_info": {"native_output_rows": [packet]}} for packet in packets]
                merged = merge_callback_outputs(callbacks, callbacks[-1])
                self.assertEqual(len(merged["output_extra_info"]["native_output_rows"]), 2)
                from unittest.mock import patch
                import omni_flow_data_flow_v2_native as live_native
                with patch.object(live_native, "plan_output_rows", wraps=live_native.plan_output_rows) as planner:
                    end = await stream.consume_rows_batch_async(resources,
                        merged["output_extra_info"]["native_output_rows"], targets, expected_start=0)
                self.assertEqual(end, 7)
                self.assertEqual(planner.call_count, 1)
                torch.testing.assert_close(targets["codes"], values["codes"])
                torch.testing.assert_close(targets["emb"], values["emb"])
                def cancel():
                    yield native_call(client, "cancel_named_request", name="stream-output")
                await run_async(cancel(), harness.native)
                self.assertGreater(harness.call(client, "health")["tmp_used_bytes"], 0)
                await run_async(stream.close_compute_buffers_steps(SimpleNamespace(_native_client=worker), info), harness.native)
                values.clear(); targets.clear()
                await resources.release_tmp_cache_async(request)
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
                client.end_request_named("stream-output")
                await resources.close_resources_async()
            asyncio.run(asyncio.wait_for(scenario(), 10))
            worker.close()


    def test_external_output_parent_sigkill_cancels_scope_but_retains_live_worker_grant(self):
        import torch
        with harness.fixture(configure=configure) as (client, config):
            context = multiprocessing.get_context("spawn")
            result = context.Queue()
            parent = context.Process(target=_external_output_parent,
                args=(harness.native.__file__, config["socket"], result))
            parent.start()
            try:
                bundle = result.get(timeout=20)
                grant = client.attach_owned_grant(json.dumps(bundle["capability"]), host=True)
                view = torch.utils.dlpack.from_dlpack(grant.dlpack(0, json.dumps(bundle["specs"][0])))
                view.fill_(81)
                os.kill(parent.pid, signal.SIGKILL)
                parent.join(5)
                self.assertEqual(parent.exitcode, -signal.SIGKILL)
                resources = adapter(client)
                request = client.begin_request("survivor")
                import queue
                completed = queue.Queue()
                def allocate():
                    try:
                        completed.put((True, resources.create_output(
                            "full", request, (512,), torch.uint8, "cpu")))
                    except BaseException as error:
                        completed.put((False, error))
                waiter = threading.Thread(target=allocate, daemon=True)
                waiter.start()
                try:
                    deadline = time.monotonic() + 5
                    while True:
                        try:
                            operations = harness.call(client, "transfer", request=dict(
                                operation="poll_request", owner=harness.owner(client),
                                request=request))["operations"]
                        except harness.native.NativeNotFound:
                            operations = []  # Producer thread has not submitted yet.
                        if any(item["status"]["state"] == "waiting_capacity" for item in operations):
                            break
                        self.assertTrue(completed.empty(), "live DLPack view must prevent admission")
                        if time.monotonic() >= deadline:
                            self.fail("native allocation did not enter capacity wait")
                        time.sleep(0.01)
                    self.assertTrue(completed.empty())
                finally:
                    del view
                    gc.collect()
                    grant.close()
                succeeded, full = completed.get(timeout=5)
                waiter.join(5)
                self.assertFalse(waiter.is_alive())
                if not succeeded:
                    raise full
                full.fill_(19)
                del full
                gc.collect()
                resources.release_tmp_cache(request)
                client.end_request_named("survivor")
                resources.close_resources()
            finally:
                if parent.is_alive():
                    parent.terminate()
                    parent.join(5)

    def test_external_tmp_producer_uses_parent_scope_and_real_worker_fence(self):
        import torch
        with harness.fixture(configure=configure) as (client, config):
            resources = adapter(client)
            harness.call(client, "observe", query=dict(action="start", session="tmp-descriptors"))
            request = client.begin_request("external", "session")

            def read_calls():
                captured = harness.call(client, "observe", query=dict(
                    action="traces", session="tmp-descriptors", trace_id="session:external"))
                return sum(span["span_key"]["node"] in ("native_rpc.tmp.read_tensor", "native_rpc.tmp.read_tensors")
                           for span in captured["trace"]["spans"])

            specs = [{"dtype":"u8", "shape":[17]}, {"dtype":"f32", "shape":[3]}]
            bundle = resources.prepare_external_outputs(request, None, ["ids", "embs"], specs, "cpu")
            ticket = json.dumps(bundle)
            worker = harness.native.Client(config["socket"])
            grant = worker.attach_owned_grant(json.dumps(bundle["capability"]), host=True)
            tensors = [torch.utils.dlpack.from_dlpack(grant.dlpack(i, json.dumps(spec))) for i, spec in enumerate(specs)]
            tensors[0].fill_(73)
            tensors[1].fill_(2.5)
            with self.assertRaises(RuntimeError):
                grant.close()  # Exported worker tensors still retain the grant.
            del tensors
            gc.collect()
            grant.close()
            wrapped = resources.await_external_outputs(bundle)
            self.assertEqual(list(wrapped), ["ids", "embs"])
            sources = [wrapped[name][0].source for name in ("ids", "embs")]
            self.assertEqual(len(sources), 2)
            self.assertTrue(all(source["owner"] == harness.owner(client) for source in sources))
            self.assertEqual(sources[0]["request"], request)
            before_reads = read_calls()
            copied = resources.copy_output_to_input(request, None, wrapped)
            copied_sources = [copied[name][0].source for name in ("ids", "embs")]
            copied_names = [source["name"] for source in copied_sources]
            self.assertEqual(read_calls() - before_reads, 0)  # Admission returns both original reader layouts.
            again = json.loads(resources._resources.export_known_outputs(request,
                copied_names, json.dumps([source["view"] for source in sources]), "cpu"))
            self.assertEqual(again, copied_sources)
            self.assertEqual(read_calls() - before_reads, 0)  # Held grants need no metadata re-query.
            self.assertEqual(len(set(copied_names)), 2)
            self.assertTrue(all(source["owner"] == harness.owner(client) for source in copied_sources))
            invalid_view = dict(sources[0]["view"], shape=[18])
            with self.assertRaises(ValueError):
                resources._resources.export_known_outputs(request, copied_names[:1],
                    json.dumps([invalid_view]), "cpu")
            resources.release_external_outputs(bundle)
            resources.release_external_outputs(bundle)  # Exact retired receipt is idempotent.
            ids = resources.get_output(copied_names[0], request, "cpu")
            embs = resources.get_output(copied_names[1], request, "cpu")
            self.assertEqual(ids.tolist(), [73] * 17)
            self.assertEqual(embs.tolist(), [2.5] * 3)
            del ids, embs
            gc.collect()
            self.assertEqual(client.resolve_request("external", "session"), request)
            # The reader admission returns the published binding after the
            # real write fence; exporting it needs no descriptor query.
            producer = resources.create_output("producer-cache", request, (4,), torch.uint8, "cpu")
            producer.fill_(41)
            before_reads = read_calls()
            producer_spec = json.dumps({"dtype": "u8", "shape": [4]})
            source = json.loads(resources._resources.export_output(producer.data_ptr(), producer_spec, "cpu"))
            again = json.loads(resources._resources.export_output(producer.data_ptr(), producer_spec, "cpu"))
            self.assertEqual(source, again)
            self.assertEqual(read_calls() - before_reads, 0)
            known = json.loads(resources._resources.export_known_outputs(request,
                ["producer-cache"], json.dumps([source["view"]]), "cpu"))[0]
            self.assertEqual(known, source)
            self.assertEqual(read_calls() - before_reads, 0)
            del producer
            gc.collect()
            resources.release_tmp_cache(request)
            # Same logical name in a new allocation must obtain a new binding.
            replacement = resources.create_output("producer-cache", request, (4,), torch.uint8, "cpu")
            replacement.fill_(42)
            before_reads = read_calls()
            new_source = json.loads(resources._resources.export_output(replacement.data_ptr(), producer_spec, "cpu"))
            self.assertEqual(read_calls() - before_reads, 0)
            self.assertNotEqual(new_source["binding"], source["binding"])
            self.assertEqual(replacement.tolist(), [42] * 4)
            del replacement
            gc.collect()
            worker.close()
            cancelled = resources._resources.prepare_external_outputs(request, ["never-attached"], json.dumps(specs[:1]), "cpu")
            resources._resources.release_external_outputs(cancelled)
            resources.release_tmp_cache(request)
            client.end_request_named("external", "session")
            resources.close_resources()

    # Generation admission/terminal now enters the same original Owner through
    # native service commands. Legacy NativeComputeStep and Python business-
    # callback positives were replaced by test_native_generation_control.py:
    # strict byte protocol, planning/import failure, real canonical workspace
    # exclusion, cancellation, duplicate terminal, capacity and startup override
    # rejection. Whole-capture guard and native-copy Unknown remain Rust gates.

    def test_native_embedding_transaction_owns_phases_outputs_and_failure_cleanup(self):
        import asyncio
        import tempfile
        import msgpack
        import zmq
        import zmq.asyncio
        import torch
        from omni_flow.utils.native_runtime.asyncio import call_native, call_native_owned
        from omni_flow.data_flow.client.tmp import external_output_sources
        with harness.fixture(configure=configure) as (client, config), tempfile.TemporaryDirectory() as directory:
            resources = adapter(client)
            worker = harness.native.Client(config["socket"])
            progress_loop = harness.native.NativeAsyncLoop()
            control = harness.native.NativeEmbeddingControl(progress=progress_loop)
            admission = harness.native.NativeGenerateAdmission()
            ingress, egress = ("ipc://" + directory + "/" + name for name in ("in", "out"))
            admission.bind_transport(ingress, egress, 8, True, 1)
            context = zmq.asyncio.Context()
            intake, sender = context.socket(zmq.PULL), context.socket(zmq.PUSH)
            intake.connect(ingress)
            sender.connect(egress)
            outputs = {"input_ids": torch.tensor([1, 2], dtype=torch.int32),
                       "input_ids_offset": torch.tensor([0, 2], dtype=torch.int32),
                       "embs": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
            declaration = harness.native.describe_embedding_tensors(outputs, None)
            serving = client.begin_request("embedding-serving")
            service = admission.embedding_service(resources._resources, 1, (serving, 1))
            from native_service_probe import calls
            invalid = [dict(version=2, request="embedding-serving", rows=[]),
                       dict(version=1, request="embedding-serving", rows=[], replicas=2),
                       dict(version=1, request="embedding-serving", rows=[], aux={"bundle": {}})]
            for reply in calls(service, [json.dumps(body).encode() for body in invalid]):
                self.assertNotEqual(json.loads(reply)["status"], "ok")
            async def call(target, name, **kwargs):
                return await call_native(getattr(target, name + "_async"), harness.native.NativeCompletionPort, **kwargs)
            async def run():
                await call(client, "register_serving", request=serving,
                    declaration_json=json.dumps(dict(revision="v1", participants=[0])))
                await call(client, "bind_serving_participants", request=serving,
                    workers_json=json.dumps([dict(participant=0, owner=harness.owner(worker))]))
                for dynamic in (False, True):
                    for fail, cancel, abi in ((False, False, False), (True, False, False), (False, True, False), (False, False, True), (True, False, True)):
                        name = f"lookup-{dynamic}-{fail}-{cancel}-{abi}"
                        request = client.begin_request(name)
                        actions = []
                        writing, proceed = asyncio.Event(), asyncio.Event()
                        async def model():
                            for phase in range(2 if dynamic else 1):
                                packet = msgpack.unpackb(await intake.recv(), raw=False)
                                self.assertEqual(packet[:4], ["EmbeddingLookupReqInput", name, None, [[1, 2]]])
                                aux = packet[4]
                                action = aux["native_action"]
                                actions.append(action)
                                write = action == "write_embedding_outputs"
                                if write:
                                    self.assertEqual(aux["native_embedding_phase"], int(dynamic))
                                # Exercise the real native continuation against
                                # this fixture's MM and ZMQ transport. The only
                                # simulated part is numerical model computation.
                                control.submit(worker, SimpleNamespace(rid=name, aux_info=aux), participant=0, phase=phase,
                                    ticket_json=aux["native_serving_computation"],
                                    **({"output_capability_json": json.dumps(aux["bundle"]["capability"])} if write else {}))
                                with self.assertRaisesRegex(RuntimeError, "native observations"):
                                    progress_loop.close()
                                while True:
                                    steps = control.snapshot()
                                    self.assertEqual(len(steps), 1)
                                    step = steps[0]
                                    if step.ready:
                                        break
                                    await asyncio.sleep(.001)
                                self.assertIsNone(step.uncertainty)
                                prepared = step.begin_compute()
                                self.assertIsNone(prepared.failure)
                                if write and cancel:
                                    writing.set()
                                    await proceed.wait()
                                values = dict(outputs, embs=torch.zeros((3, 3))) if write and fail else outputs
                                step.complete_tensor_outputs(values, stream=0)
                                while True:
                                    control.snapshot()
                                    if step.ready:
                                        break
                                    await asyncio.sleep(.001)
                                self.assertIsNone(step.uncertainty)
                                response = step.native_result
                                reply = ["EmbeddingLookupReqOutput", name, None, response["output_dict"],
                                         step.failure or response["error"]]
                                await sender.send(msgpack.packb(reply, use_bin_type=True))
                                step.retire()
                        model_task = asyncio.create_task(model())
                        result = None
                        try:
                            async def native_call():
                                if abi:
                                    from native_service_probe import calls
                                    body = json.dumps(dict(version=1, request=name, rows=[[1, 2]],
                                        declaration=None if dynamic else declaration)).encode()
                                    # Test harness only: drive the public C ABI while the simulated
                                    # numerical worker uses this test's asyncio loop.
                                    reply = json.loads((await asyncio.to_thread(calls, service, [body]))[0])
                                    if reply["status"] != "ok":
                                        raise ValueError(json.dumps(reply))
                                    return json.dumps(reply["data"])
                                return await call_native_owned(admission.embedding_outputs_async,
                                    harness.native.NativeCompletionPort, resources=resources._resources,
                                    request_json=json.dumps(dict(rid=name, request=request, rows=[[1, 2]],
                                        replicas=1, declaration=None if dynamic else declaration, serving=[serving, 1])))
                            pending = asyncio.create_task(native_call())
                            if cancel:
                                await writing.wait()
                                for _ in range(2):
                                    pending.cancel()
                                    await asyncio.sleep(0)
                                    self.assertFalse(pending.done(), "caller cleanup must await physical output completion")
                                proceed.set()
                            result = await pending
                        except asyncio.CancelledError:
                            self.assertTrue(cancel)
                        except Exception as error:
                            if not fail:
                                raise
                            self.assertIn("specification changed", str(error))
                        else:
                            self.assertFalse(fail or cancel)
                            result = json.loads(result)
                            wrapped = external_output_sources(result["logical_names"], result["device"], result["sources"])
                            actual = (await resources.get_real_tensor_async(wrapped))
                            for field, expected in outputs.items():
                                self.assertTrue(torch.equal(actual[field], expected), field)
                            del actual, wrapped
                        await model_task
                        self.assertEqual(actions, (["describe_embedding_outputs"] if dynamic else []) + ["write_embedding_outputs"])
                        status = json.loads(await call(client, "serving_status", request=serving))
                        self.assertEqual(status["active_activations"], 0)
                        resources.release_tmp_cache(request)
                        client.end_request_named(name)
                await call(admission, "close")
                control.close()
                progress_loop.close()
                client.end_request_named("embedding-serving")
            try:
                asyncio.run(asyncio.wait_for(run(), 30))
            finally:
                intake.close(0)
                sender.close(0)
                context.term()
            resources.close_resources()
            worker.close()
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def test_framework_embedding_roundtrip_canonical_specs_and_failed_request_cleanup(self):
        import torch
        with harness.fixture(configure=configure) as (client, config):
            resources = adapter(client)
            worker = harness.native.Client(config["socket"])
            outputs = {"input_ids": torch.tensor([1, 2], dtype=torch.int32),
                       "input_ids_offset": torch.tensor([0, 2], dtype=torch.int32),
                       "embs": torch.ones((2, 3), dtype=torch.bfloat16)}
            declaration = harness.native.describe_embedding_tensors(outputs, None)
            request = client.begin_request("embedding-canonical")
            for invalid in ({"native_action": "unknown"},
                            {"native_action": "write_embedding_outputs", "native_embedding_phase": True},
                            {"native_action": "write_embedding_outputs", "native_embedding_phase": 2}):
                control = harness.native.NativeEmbeddingControl()
                with self.assertRaises(ValueError):
                    control.submit_request(worker, SimpleNamespace(rid="invalid", aux_info=invalid), participant=0, writer=True)
                self.assertFalse(control.pending)
                control.close()
            for wrong in ("shape", "dtype", "strides", "offset", "names", False):
                bundle = resources.prepare_external_outputs(request, None, declaration["names"], declaration["specs"])
                async def write_prepared():
                    import asyncio
                    control = harness.native.NativeEmbeddingControl()
                    request_dto = SimpleNamespace(rid="embedding-canonical", aux_info=dict(
                        native_action="write_embedding_outputs", native_embedding_phase=1, bundle=bundle))
                    control.submit_request(worker, request_dto, participant=0, writer=True)
                    while True:
                        step = control.snapshot()[0]
                        if step.ready:
                            break
                        await asyncio.sleep(.001)
                    self.assertIsNone(step.uncertainty)
                    prepared = step.begin_compute()
                    self.assertIsNone(prepared.failure)
                    values = outputs
                    if wrong == "shape":
                        values = dict(outputs, embs=torch.ones((3, 3), dtype=torch.bfloat16))
                    elif wrong == "dtype":
                        values = dict(outputs, embs=torch.ones((2, 3), dtype=torch.float16))
                    elif wrong == "strides":
                        bundle["specs"][2] = bundle["specs"][2] | {"strides": [3, 1]}
                    elif wrong == "offset":
                        bundle["specs"][2] = bundle["specs"][2] | {"offset": 2}
                    elif wrong == "names":
                        values = {"wrong": outputs["input_ids"], **{k: v for k, v in outputs.items() if k != "input_ids"}}
                    step.complete_tensor_outputs(values, stream=0)
                    while True:
                        control.snapshot()
                        if step.ready:
                            break
                        await asyncio.sleep(.001)
                    self.assertIsNone(step.uncertainty)
                    response = step.native_result
                    if wrong:
                        self.assertIn("specification changed", response["error"])
                    else:
                        self.assertFalse(response["error"])
                    step.retire()
                    control.close()
                import asyncio
                asyncio.run(write_prepared())
                if wrong:
                    resources.release_external_outputs(bundle)
                    continue
                wrapped = resources.await_external_outputs(bundle)
                sources = [wrapped[name][0].source for name in outputs]
                copied = resources.copy_output_to_input(request, None, wrapped)
                resources.release_external_outputs(bundle)
                for name, expected in outputs.items():
                    actual = asyncio.run(resources.get_real_tensor_async({name: copied[name]}))[name]
                    self.assertEqual(actual.dtype, expected.dtype)
                    self.assertTrue(torch.equal(actual, expected))
                    del actual
            resources.release_tmp_cache(request)
            client.end_request_named("embedding-canonical")
            resources.close_resources()
            worker.close()
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def test_tmp_idle_release_preserves_same_request_and_global_allocation(self):
        import torch
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("stream", "session")
            harness.call(client, "register", request=dict(owner=harness.owner(client), request=request,
                pools=[dict(config=dict(name="global-idle", slots=4, page_bytes=32,
                    storage=dict(medium="host")), domain="global", aligned_group="idle-group")]))
            harness.call(client, "register_aligned_group", request=dict(owner=harness.owner(client),
                request=request, name="idle-group", pools=["global-idle"]))
            lease = client.kv_sequence_prepare(json.dumps(dict(resource="state", component="data",
                pool="global-idle", rank=None, components=[])), request,
                json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=1)))
            slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
            resources.release_tmp_cache(request)  # Empty idle epoch must not end request.
            self.assertEqual(client.resolve_request("stream", "session"), request)
            for ready in (True, False, True):
                tensor = resources.create_output("frame", request, (8,), torch.uint8, "cpu")
                tensor.fill_(31)
                if ready:
                    wire = resources.wrap_output_for_return({"frame": tensor})
                    del wire
                del tensor
                gc.collect()
                resources.release_tmp_cache(request)
                self.assertEqual(client.resolve_request("stream", "session"), request)
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            producer = lease.begin_kv(slots)
            from omni_flow.data_flow.client.forward import NativeForwardAccess
            access = NativeForwardAccess.from_capabilities(client, producer.capabilities, device="cpu", rank=0)
            grant = access.grants[0]
            view = torch.utils.dlpack.from_dlpack(grant.dlpack(0, '{"dtype":"u8","shape":[32]}'))
            view.fill_(83)
            del view
            grant.close()
            producer.seal(slots, [9001])
            lease.publish(producer).result(5)
            self.assertEqual(harness.call(client, "read", resource="state", component="data", page_id=9001,
                                          pool="global-idle")["bytes"], [83] * 32)
            lease.close()
            client.cancel_named_request("stream", "session")
            resources.release_tmp_cache(request)
            client.end_request_named("stream", "session")
            with self.assertRaises(RuntimeError):
                client.resolve_request("stream", "session")
            resources.close_resources()

    def test_two_mm_native_typed_tcp_copy(self):
        self.tcp_roundtrip("cpu", "cpu")

    def test_two_mm_native_typed_tcp_ssd_staging(self):
        self.tcp_roundtrip("cpu", "cpu", file_backing=True)

    def test_two_mm_native_typed_tcp_gpu_staging(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        for source, target in [("cpu", "cuda:0"), ("cuda:0", "cpu"), ("cuda:0", "cuda:0")]:
            with self.subTest(source=source, target=target):
                self.tcp_roundtrip(source, target)

    def test_two_mm_native_typed_tcp_gpu_capacity_resume_and_cancel(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        for pressure in ("resume", "cancel"):
            with self.subTest(pressure=pressure):
                self.tcp_roundtrip("cuda:0", "cuda:0", pressure)

    def tcp_roundtrip(self, source_device, target_device, pressure=None, file_backing=False):
        if not getattr(harness, "tcp", False):
            self.skipTest("explicit --tcp required")
        import torch
        library = os.environ.get("OMNI_FLOW_V2_TRANSFER_LIBRARY")
        if not library or not Path(library).is_file():
            raise RuntimeError("explicit TCP gate requires OMNI_FLOW_V2_TRANSFER_LIBRARY pointing to the built transfer engine")
        host = os.environ.get("OMNI_FLOW_V2_TRANSFER_HOST") or socket.gethostbyname(socket.gethostname())
        def free_port():
            with socket.socket() as probe:
                probe.bind((host, 0))
                return probe.getsockname()[1]
        secret_name = "DFV2_TYPED_REMOTE_TEST_SECRET"
        old_secret = os.environ.get(secret_name)
        os.environ[secret_name] = "typed-remote-test-credential-00000000000000000000"
        def setup(label):
            def apply(config):
                configure(config)
                if file_backing:
                    config["pools"].append(dict(name="ssd", slots=16, page_bytes=32,
                        storage=dict(medium="file", volume="tensor-test", directory=str(Path(config["socket"]).parent), durability="buffered")))
                    config["pool_domains"]["ssd"] = "tmp"
                config["endpoint"] = f"{host}:{free_port()}"
                config["namespace"] = "typed-remote-test"
                config["transport"] = dict(kind="mooncake",
                    library=library,
                    host=host, port=free_port(), protocol="tcp", timeout_ms=5000)
                config["remote"] = dict(bind=config["endpoint"], namespace="typed-remote-test",
                    token_env=secret_name, allowed_peers=[host], max_connections=16, handshake_ms=5000,
                    staging_pool="cpu")
            return apply
        try:
            with harness.fixture(device=source_device.startswith("cuda"), configure=setup("source")) as (source_client, _), \
                    harness.fixture(device=target_device.startswith("cuda"), configure=setup("receiver")) as (target_client, _):
                source = adapter(source_client, device=source_device)
                target = adapter(target_client, device=target_device)
                source_request = source_client.next_request_id()
                target_request = target_client.next_request_id()
                tensor = source.create_output("remote", source_request, (70,), torch.uint8, source_device)
                tensor.copy_(torch.arange(70, dtype=torch.uint8))
                wire = source.wrap_output_for_return({"x": tensor, "slice": tensor[1::3]})
                if file_backing:
                    source_info = wire["x"][0].source
                    operation = source_client.next_id()
                    harness.call(source_client, "tmp", request=dict(operation="copy_tensors",
                        owner=harness.owner(source_client), request=source_request, operation_id=operation,
                        source=harness.owner(source_client), source_request=source_request,
                        names=[[source_info["name"], "file-source"]], expected=[source_info["binding"]], pool="ssd"))
                    source_client.operation(source_request, operation).result(10)
                    descriptor = harness.call(source_client, "tmp", request=dict(operation="read_tensor",
                        owner=harness.owner(source_client), request=source_request, name="file-source"))
                    selector = dict(resource="tmp", owner=harness.owner(source_client), request=source_request,
                                    name="file-source", **descriptor)
                    operation = target_client.next_id()
                    harness.call(target_client, "tmp", request=dict(operation="remote_copy_tensors",
                        owner=harness.owner(target_client), request=target_request, operation_id=operation,
                        address=source_info["remote_address"], selectors=[selector], names=["file-target"], pool="ssd"))
                    target_client.operation(target_request, operation).result(10)
                    operation = target_client.next_id()
                    harness.call(target_client, "tmp", request=dict(operation="copy_tensors",
                        owner=harness.owner(target_client), request=target_request, operation_id=operation,
                        source=harness.owner(target_client), source_request=target_request,
                        names=[["file-target", "host-target"]], pool="cpu"))
                    target_client.operation(target_request, operation).result(10)
                    actual = target.get_output("host-target", target_request, "cpu")
                    values = {"x": actual, "slice": actual[1::3]}
                elif pressure:
                    held_request = target_client.next_request_id()
                    blocker = target.create_output("full-gpu", held_request, (512,), torch.uint8, target_device)
                    blocker.zero_()
                    results, errors = [], []
                    def copy_waiter():
                        try:
                            results.append(target.copy_output_to_input(target_request, None, wire,
                                {"x": target_device, "slice": target_device}))
                        except BaseException as error:
                            errors.append(error)
                    waiter = threading.Thread(target=copy_waiter)
                    waiter.start()
                    deadline = time.monotonic() + 10
                    while not (health := harness.call(target_client, "health"))["allocation_scheduler"]["pending_waits"].get("capacity_event"):
                        self.assertFalse(errors)
                        self.assertLess(time.monotonic(), deadline, health)
                        time.sleep(0.001)
                    # Two independently published views may require separate
                    # bounded staging leases even when they share backing.
                    # Wait for actual capacity suspension, not one copy's size.
                    self.assertGreater(health["tmp_used_bytes"], 512)
                    self.assertLessEqual(health["tmp_used_bytes"], 512 + 2 * 96)
                    # Verify the blocked continuation remains live across native
                    # completion, not just the initial reservation scheduling.
                    time.sleep(0.1)
                    self.assertTrue(waiter.is_alive())
                    if pressure == "cancel":
                        target_client.cancel_request(target_request)
                        waiter.join(10)
                        self.assertFalse(waiter.is_alive())
                        self.assertTrue(errors)
                        target.release_tmp_cache(target_request)
                    del blocker
                    gc.collect()
                    target.release_tmp_cache(held_request)
                    if pressure == "cancel":
                        del tensor
                        gc.collect()
                        source.release_tmp_cache(source_request)
                        source.close_resources()
                        target.close_resources()
                        self.assertEqual(harness.call(source_client, "health")["tmp_used_bytes"], 0)
                        self.assertEqual(harness.call(target_client, "health")["tmp_used_bytes"], 0)
                        return
                    waiter.join(10)
                    self.assertFalse(waiter.is_alive())
                    self.assertEqual(errors, [])
                    copied = results[0]
                else:
                    copied = target.copy_output_to_input(target_request, None, wire, {"x": target_device, "slice": target_device})
                if not file_backing:
                    values = asyncio.run(target.get_real_tensor_async(copied))
                    actual = values["x"]
                self.assertEqual(actual.tolist(), list(range(70)))
                self.assertEqual(values["slice"].tolist(), list(range(1, 70, 3)))
                self.assertEqual(values["slice"].stride(), (3,))
                del tensor, actual, values
                gc.collect()
                source.release_tmp_cache(source_request)
                target.release_tmp_cache(target_request)
                source.close_resources()
                target.close_resources()
                # File-staging operations below deliberately use the raw SDK,
                # so their bindings are not in either framework resource map.
                # Finish the actual original requests, including those names.
                source_client.release_request(source_request)
                target_client.release_request(target_request)
                self.assertEqual(harness.call(source_client, "health")["tmp_used_bytes"], 0)
                self.assertEqual(harness.call(target_client, "health")["tmp_used_bytes"], 0)
        finally:
            if old_secret is None:
                os.environ.pop(secret_name, None)
            else:
                os.environ[secret_name] = old_secret

    def test_graph_dto_actual_cross_owner_copy_strided_view_and_streamed_name_reuse(self):
        import torch
        from omni_flow.data_flow.client.types import AllocationInfo
        with harness.fixture(configure=configure) as (client, config):
            producer = adapter(client)
            request = client.next_request_id()
            first = producer.create_output("frames", request, (4, 4), torch.int32, "cpu")
            first.copy_(torch.arange(16, dtype=torch.int32).reshape(4, 4))
            # A sliced tensor has lost Python attributes; native checked address
            # lookup must recover its allocation and retain exact strides.
            frame = producer.wrap_output_for_return({"view": first[1:3, ::2], "tokens": [1, 2, 3],
                                                       "nothing": None, "config": {"mode": "test"}})
            wire = frame
            wire = {name: [AllocationInfo.from_json(item.to_dict()) for item in items] for name, items in wire.items()}
            second = producer.create_output("frames", request, (2,), torch.int32, "cpu")
            second.fill_(99)
            self.assertNotEqual(producer.wrap_output_for_return({"frame": second})["frame"][0].source["name"],
                                frame["view"][0].source["name"])
            receiver_client = harness.native.Client(config["socket"])
            receiver = adapter(receiver_client)
            destination = receiver_client.next_request_id()
            try:
                copied = receiver.copy_output_to_input(destination, None, wire)
                values = asyncio.run(receiver.get_real_tensor_async(copied))
                self.assertEqual(values["view"].tolist(), [[4, 6], [8, 10]])
                self.assertEqual(values["view"].stride(), (4, 2))
                self.assertEqual(values["tokens"].tolist(), [1, 2, 3])
                self.assertIsNone(values["nothing"])
                self.assertEqual(values["config"], {"mode": "test"})
                del first, second, values
                gc.collect()
                producer.release_tmp_cache(request)
                receiver.release_tmp_cache(destination)
                producer.close_resources()
                receiver.close_resources()
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            finally:
                receiver_client.close()

    def weight_roundtrip(self, device="cpu"):
        import torch
        from omni_flow.compute_flow.utils import shared_weight as shared
        class Model(torch.nn.Module):
            def __init__(self, name):
                super().__init__()
                self.y = torch.nn.Parameter(torch.zeros((4, 4), device=device))
                self.register_parameter(name, torch.nn.Parameter(torch.zeros((4, 4), device=device)))
        def load(model):
            with torch.no_grad():
                for name, tensor in model.named_parameters():
                    tensor.fill_(3 if name == "y" else 7)
        with harness.fixture(device=device.startswith("cuda"), configure=configure) as (client, config):
            first = adapter(client, device=device)
            a = shared.load_model_shared(manager=SimpleNamespace(params_manager=first),
                weight_root="actual-checkpoint", target_device=device,
                build_model=lambda: Model("x"), load_weights=load)
            self.assertEqual(a.y.tolist(), [[3.] * 4] * 4)
            used = harness.call(client, "health")["weight_used_bytes"]
            self.assertEqual(used, 160)  # sentinel unit + two 64-byte spans
            second_client = harness.native.Client(config["socket"])
            second = adapter(second_client, device=device)
            try:
                b = shared.load_model_shared(manager=SimpleNamespace(params_manager=second),
                    weight_root="actual-checkpoint", target_device=device,
                    build_model=lambda: Model("z"), load_weights=load)
                self.assertEqual(b.y.tolist(), a.y.tolist())
                self.assertEqual(b.z.tolist(), [[7.] * 4] * 4)
                self.assertEqual(harness.call(client, "health")["weight_used_bytes"], used + 64)
                # SharedWeightV2's actual SkipWriteParameter protects the common leaf.
                with torch.no_grad():
                    b.y.fill_(999)
                self.assertEqual(a.y.tolist(), [[3.] * 4] * 4)
                with self.assertRaisesRegex(RuntimeError, "live views"):
                    first.close_resources()
                del a, b
                gc.collect()
                first.close_resources()
                second.close_resources()
                self.assertEqual(harness.call(client, "health")["weight_used_bytes"], 224)
            finally:
                second_client.close()

    def test_real_shared_weight_v2_cross_class_cpu(self):
        self.weight_roundtrip()

    def test_real_shared_weight_cuda_capacity_is_not_preallocated(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        import torch
        def lazy_config(config):
            configure(config)
            # A budget larger than the physical GPU must not be cudaMalloc'ed.
            for pool in config["pools"]:
                if pool["name"] == "gpu_weights":
                    pool.update(slots=65536, page_bytes=16 * 1024 * 1024)
        with harness.fixture(device=True, configure=lazy_config) as (client, _):
            resources = adapter(client, device="cuda:0")
            resources.acquire_device_load_lock(device="cuda:0", owner_id="lazy")
            tensor, owner = resources.alloc_shared_weight("small", (4,), torch.float32, "cuda:0")
            self.assertTrue(owner)
            tensor.fill_(17)
            resources.mark_shared_weight_loaded("small", "cuda:0")
            resources.release_device_load_lock(device="cuda:0", owner_id="lazy")
            self.assertEqual(tensor.tolist(), [17.] * 4)
            del tensor
            gc.collect()
            resources.close_resources()

    def test_real_shared_weight_v2_cross_class_cuda(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        self.weight_roundtrip("cuda:0")

    def test_real_shared_weight_v2_packed_int8_leaves(self):
        for profile in ("Int8WeightOnlyConfig", "Int8DynamicActivationInt8WeightConfig"):
            with self.subTest(profile=profile):
                self.packed_roundtrip(profile, "cpu")

    def test_real_shared_weight_v2_packed_fp8_cuda_leaves(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        for profile in ("Float8WeightOnlyConfig", "Float8DynamicActivationFloat8WeightConfig"):
            with self.subTest(profile=profile):
                self.packed_roundtrip(profile, "cuda:0")

    def packed_roundtrip(self, profile, device):
        import torch
        from torch import nn
        try:
            import torchao.quantization as quantization
        except ImportError:
            self.skipTest("torchao is unavailable")
        from omni_flow.compute_flow.utils import shared_weight as shared
        def packed_config(config):
            configure(config)
            for pool in config["pools"]:
                if pool["name"] in ("weights", "gpu_weights"):
                    pool["slots"] = 1024
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
            def forward(self, value):
                return self.proj(value)
        counts = {"load": 0, "postprocess": 0}
        def load(model):
            counts["load"] += 1
            with torch.no_grad():
                model.proj.weight.copy_(torch.randn_like(model.proj.weight))
        def postprocess(model):
            counts["postprocess"] += 1
            quantization.quantize_(model, getattr(quantization, profile)())
            model.eval()
        with harness.fixture(device=device.startswith("cuda"), configure=packed_config) as (client, _):
            resources = adapter(client, model="packed-checkpoint", device=device)
            manager = SimpleNamespace(params_manager=resources)
            models = [shared.load_model_shared(manager, "packed-checkpoint", device, Model,
                        load, postprocess, finalize_before_follower_bind=True) for _ in range(2)]
            first = dict(shared._packed_leaf_items(models[0].proj.weight))
            second = dict(shared._packed_leaf_items(models[1].proj.weight))
            self.assertEqual(first.keys(), second.keys())
            self.assertTrue(first)
            self.assertTrue(all(first[key].data_ptr() == second[key].data_ptr() for key in first))
            self.assertEqual(counts, {"load": 1, "postprocess": 2})
            value = torch.randn(2, 64, dtype=torch.bfloat16, device=device)
            self.assertTrue(torch.equal(models[0](value), models[1](value)))
            del models, first, second
            gc.collect()
            resources.close_resources()

    def test_async_single_output_cache_roundtrip_uses_native_entries(self):
        import asyncio
        import torch
        from omni_flow.data_flow.client.manager import NativeDataFlowManager
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            for name in ("create_output", "publish_output"):
                self.assertIsNotNone(NativeDataFlowManager.native_async_method(resources, name))

            async def scenario():
                request, probe = client.next_request_id(), client.next_request_id()
                source = await resources.create_output_async("source", request, (70,), torch.uint8, "cpu")
                source.fill_(23)
                self.assertTrue(await resources.publish_output_async(
                    "source", request, "cpu", "async-cache", aux={"owned": True}))
                cached, info = await resources.create_output_async(
                    "cached", probe, None, None, "cpu", cache_key="async-cache", query_only=True)
                self.assertEqual(cached.tolist(), [23] * 70)
                self.assertEqual(info.aux, {"owned": True})
                self.assertTrue(info.cache_hit)
                self.assertEqual(await resources.create_output_async(
                    "missing", probe, None, None, "cpu", cache_key="absent", query_only=True), (None, None))
                del source, cached
                gc.collect()
                await resources.release_tmp_cache_async(probe)
                await resources.release_tmp_cache_async(request)
            asyncio.run(scenario())
            resources.close_resources()
            harness.call(client, "tmp", request=dict(operation="clear_cache"))
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def test_cuda_async_compute_cache_publication_keeps_nondefault_stream(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        import asyncio
        import torch
        from omni_flow.compute_flow.utils.resource_program import resource_program, capture_compute_context
        from omni_flow.utils.native_runtime.calls import adapter_call
        with harness.fixture(device=True, configure=configure) as (client, _):
            resources = adapter(client, device="cuda:0")
            request, probe = client.next_request_id(), client.next_request_id()
            stream = torch.cuda.Stream(device=0)

            @resource_program
            def compute():
                source = yield adapter_call(resources, "create_output", "source", request, (70,), torch.uint8, "cuda:0")
                torch.cuda._sleep(2000000)
                source.fill_(37)
                yield adapter_call(resources, "publish_output", "source", request, "cuda:0", "async-stream")
                cached, info = yield adapter_call(resources, "create_output", "cached", probe, None, None, "cuda:0",
                                                  cache_key="async-stream", query_only=True)
                self.assertTrue(info.cache_hit)
                return cached.cpu().tolist()

            owner = harness.native.NativeAsyncLoop()
            with torch.cuda.device(0), torch.cuda.stream(stream), capture_compute_context():
                call = owner.submit(compute.asynchronous())
            deadline = time.monotonic() + 10
            while not call.done():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.001)
            self.assertEqual(call.result(), [37] * 70)
            owner.close()
            gc.collect()
            async def release():
                await resources.release_tmp_cache_async(probe)
                await resources.release_tmp_cache_async(request)
            asyncio.run(release())
            resources.close_resources()
            harness.call(client, "tmp", request=dict(operation="clear_cache"))
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def test_cuda_bundle_publication_preserves_concurrent_graph_capture(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        import torch
        from omni_flow.compute_flow.encoder.cache import EncodeCacheMixin
        from omni_flow.compute_flow.utils.resource_program import capture_compute_context
        with harness.fixture(device=True, configure=configure) as (client, _):
            resources = adapter(client, device="cuda:0")
            host = EncodeCacheMixin()
            host.memory_manager = resources
            request = client.next_request_id()
            producer_stream, capture_stream = torch.cuda.Stream(), torch.cuda.Stream()
            x = torch.ones(8, device="cuda")
            torch.cuda.synchronize()
            entered, released = threading.Event(), threading.Event()
            errors, outputs = [], []

            def capture():
                torch.cuda.set_device(0)
                try:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=capture_stream, capture_error_mode="thread_local"):
                        result = x + 1
                        entered.set()
                        if not released.wait(20):
                            raise TimeoutError("cache publication did not finish")
                        result = result + 2
                    graph.replay()
                    capture_stream.synchronize()
                    outputs.append(result)
                except BaseException as error:
                    errors.append(error)
                finally:
                    entered.set()
                    torch.cuda.set_stream(torch.cuda.default_stream())

            thread = threading.Thread(target=capture)
            owner = harness.native.NativeAsyncLoop()
            thread.start()
            try:
                self.assertTrue(entered.wait(10))
                with torch.cuda.stream(producer_stream), capture_compute_context():
                    call = owner.submit(host._publish_cached_tensor_bundle_async(
                        SimpleNamespace(gc_id=request, session_id=None), storage_name="bundle",
                        cache_key="capture-safe", tensors={"value": x}, device="cuda:0"))
                deadline = time.monotonic() + 15
                while not call.done():
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.001)
                views, published = call.result()
                self.assertTrue(published)
            finally:
                released.set()
                thread.join(25)
                owner.close()
            self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])
            torch.testing.assert_close(outputs[0], torch.full_like(x, 4))
            torch.testing.assert_close(views["value"], x)
            del views, call
            gc.collect()
            asyncio.run(resources.release_tmp_cache_async(request))
            resources.close_resources()
            harness.call(client, "tmp", request=dict(operation="clear_cache"))
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def test_async_single_output_capacity_wait_allows_release_on_same_loop(self):
        import asyncio
        import torch
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)

            async def scenario():
                holder, waiter = client.next_request_id(), client.next_request_id()
                occupied = await resources.create_output_async("full", holder, (512,), torch.uint8, "cpu")
                pending = asyncio.create_task(resources.create_output_async("next", waiter, (32,), torch.uint8, "cpu"))
                await asyncio.sleep(.03)
                self.assertFalse(pending.done())
                del occupied
                gc.collect()
                await resources.release_tmp_cache_async(holder)
                result = await asyncio.wait_for(pending, 3)
                self.assertEqual(tuple(result.shape), (32,))
                reference = weakref.ref(result)
                del result, pending
                # Let asyncio retire the completed task's wakeup handle before
                # checking that the native owner has no remaining Python view.
                await asyncio.sleep(0)
                gc.collect()
                self.assertIsNone(reference(), "completed allocation observer still owns the tensor")
                await resources.release_tmp_cache_async(waiter)
            asyncio.run(scenario())
            resources.close_resources()
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def test_tmp_batch_cache_unknown_shape_and_real_release(self):
        import torch
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.next_request_id()
            a, b = resources.create_outputs([
                dict(param_name="a", req_id=request, shape=(70,), dtype=torch.uint8, device="cpu"),
                dict(param_name="b", req_id=request, shape=(2,), dtype=torch.int64, device="cpu"),
            ])
            a.fill_(9)
            b.fill_(17)
            resources.publish_output("a", request, "cpu", "cached-a", aux={"source": "real"})
            self.assertEqual(resources.get_output("b", request, "cpu").tolist(), [17, 17])
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 128)
            probe = client.next_request_id()
            cached, info = resources.create_output("probe", probe, None, None, "cpu",
                                                    cache_key="cached-a", query_only=True)
            self.assertTrue(info.cache_hit)
            self.assertEqual(info.aux, {"source": "real"})
            self.assertEqual(cached.tolist(), [9] * 70)
            repeated, repeated_info = resources.create_output("probe", probe, None, None, "cpu",
                                                               cache_key="cached-a", query_only=True)
            self.assertTrue(repeated_info.cache_hit)
            self.assertEqual(repeated.data_ptr(), cached.data_ptr())
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 128)
            missing = resources.create_output("missing", probe, None, None, "cpu",
                                              cache_key="absent", query_only=True)
            self.assertEqual(missing, (None, None))
            with self.assertRaisesRegex(RuntimeError, "live views"):
                resources.release_tmp_cache(request)
            del a, b, cached, repeated
            gc.collect()
            resources.release_tmp_cache(request)
            resources.release_tmp_cache(probe)
            resources.close_resources()
            self.assertEqual(harness.call(client, "tmp", request=dict(operation="clear_cache"))["evicted"], 1)
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def test_explicit_workspace_reuses_original_allocation_across_steps(self):
        self._workspace_reuse("cpu")

    def test_cuda_explicit_workspace_local_checkpoints_do_not_retire_grants(self):
        if not harness.cuda:
            self.skipTest("requires --cuda")
        self._workspace_reuse("cuda:0")

    def _workspace_reuse(self, device):
        import asyncio
        import torch
        from omni_flow.utils.native_runtime.asyncio import call_native
        from omni_flow.data_flow.client.forward.external import grant_tensor
        with harness.fixture(device=device!="cpu",configure=configure) as (client, _):
            resources=adapter(client, device=device)
            request=client.begin_request("explicit-workspace")
            spec={"dtype":"i64", "shape":[8]}
            port=harness.native.NativeCompletionPort
            async def scenario():
                workspace=await call_native(resources._resources.prepare_external_workspace_async, port,
                    request=request,names=["workspace"],specs_json=json.dumps([spec]),device_name=device,participants=2)
                local=workspace.grant
                capability=json.loads(workspace.peer_capabilities)[0]
                peer=await call_native(client.attach_owned_grant_async,port,
                    capability_json=json.dumps(capability),ordinal=0,host=device=="cpu",read_only=False)
                peer.prepare_checkpoints()
                allocated=harness.call(client,"health")["tmp_used_bytes"]
                self.assertGreater(allocated,0)
                stream=None if device=="cpu" else torch.cuda.Stream(device=device)
                for step in range(20):
                    if stream is not None:
                        with torch.cuda.stream(stream):
                            tensor=grant_tensor(local,0,spec);tensor.fill_(step);del tensor
                            local.record_checkpoint(stream.cuda_stream)
                        await call_native(local.wait_checkpoint_async,port)
                    else:
                        tensor=grant_tensor(local,0,spec);tensor.fill_(step);del tensor
                    if stream is not None:
                        with torch.cuda.stream(stream):
                            tensor=grant_tensor(peer,0,spec);result=tensor.clone();del tensor
                            peer.record_checkpoint(stream.cuda_stream)
                        await call_native(peer.wait_checkpoint_async,port)
                    else:
                        tensor=grant_tensor(peer,0,spec);result=tensor.clone();del tensor
                    self.assertEqual(result.tolist(),[step]*8);del result
                    self.assertFalse(local.closed);self.assertFalse(peer.closed)
                self.assertEqual(harness.call(client,"health")["tmp_used_bytes"],allocated)
                if stream is not None:
                    with torch.cuda.stream(stream):
                        peer.record_completion(stream.cuda_stream);local.record_completion(stream.cuda_stream)
                    await call_native(peer.wait_completion_async,port,timeout=None)
                else:
                    await call_native(peer.close_async,port)
                await call_native(workspace.close_async,port)
                await call_native(workspace.close_async,port)
                self.assertEqual(harness.call(client,"health")["tmp_used_bytes"],0)
            asyncio.run(scenario())
            client.release_request(request)
            resources.close_resources()

    def test_prepared_transport_reuses_cpu_workspace_and_distinct_consumers(self):
        self._prepared_transport(("cpu","cpu"))

    def test_prepared_transport_reuses_cuda_workspace_and_distinct_consumers(self):
        if not harness.cuda:self.skipTest("requires --cuda")
        self._prepared_transport(("cuda:0","cuda:0"))

    def _prepared_transport(self, devices):
        import asyncio
        import torch
        from omni_flow.data_flow.client.forward.workspace import PreparedForwardWorkspace
        from prepared_external_fixture import PreparedWorkerProbe
        with harness.fixture(device=devices[0]!="cpu",configure=configure) as (client,_):
            resources=adapter(client,device=devices[0]);request=client.begin_request("prepared-transport")
            async def scenario():
                executor=harness.native.NativeBusinessSession().export_native_executor()
                workspace=await PreparedForwardWorkspace.create_async((resources,request),devices,256,128,1,executor=executor)
                for rank,device in enumerate(devices):
                    ordinal=torch.device(device).index or 0
                    stream=0 if device=="cpu" else torch.cuda.current_stream(device).cuda_stream
                    with self.assertRaisesRegex(ValueError,"must be prepared"):
                        client.claim_workspace_grant(json.dumps(workspace.peer_caps[rank][0]),ordinal,device=="cpu",stream)
                    client.prepare_workspace_grants(json.dumps(workspace.peer_caps[rank]),ordinal,device=="cpu",stream)
                probes = [PreparedWorkerProbe(harness.native, client, device, rank,
                    lambda values, output: None if output is None else output.copy_(values["x"] * values["scale"]))
                    for rank, device in enumerate(devices)]
                for probe in probes:
                    await probe.prepare(workspace)
                retained_bytes=harness.call(client,"health")["tmp_used_bytes"]
                for step in range(10):
                    source=torch.arange(8,dtype=torch.int64)[::2]+step
                    values,output=await workspace.pack_async({"x":source,"scale":2},(4,),torch.int64)
                    for probe in probes:
                        await probe.forward(workspace, values, output, "x")
                    result=await workspace.result_async((4,),torch.int64,devices[1])
                    self.assertEqual(result.tolist(),(source*2).tolist());del result
                    self.assertEqual(harness.call(client,"health")["tmp_used_bytes"],retained_bytes)
                # A changed shape cannot silently allocate during a model step.
                with self.assertRaisesRegex(ValueError,"prepared workspace capacities"):
                    await workspace.pack_async({"x":torch.zeros(100,dtype=torch.int64)},(4,),torch.int64)
                for caps in workspace.peer_caps:client.finish_workspace_grants(json.dumps(caps))
                await workspace.close_async()
                self.assertEqual(harness.call(client,"health")["tmp_used_bytes"],0)
            asyncio.run(scenario());client.release_request(request);resources.close_resources()

    def test_native_per_device_lock_serializes_distinct_same_client_roles(self):
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            resources.acquire_device_load_lock("cpu", "role-A")
            acquired = threading.Event()
            errors = []
            def role_b():
                try:
                    resources.acquire_device_load_lock("cpu", "role-B", poll_timeout=5)
                    acquired.set()
                    resources.release_device_load_lock("cpu", "role-B")
                except BaseException as error:
                    errors.append(error)
            thread = threading.Thread(target=role_b)
            thread.start()
            self.assertFalse(acquired.wait(0.05))
            resources.release_device_load_lock("cpu", "role-A")
            thread.join(5)
            self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])
            self.assertTrue(acquired.is_set())
            resources.close_resources()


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
