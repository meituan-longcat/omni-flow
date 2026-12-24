"""Real MM + original generation owner for numerical batch integration tests.

Python constructs test data and the SGLang numerical DTO only. Planning,
imports, history reads, claims, completion, cancellation and retirement run on
NativeComputeControl's original Entries. No legacy RequestCache resource
methods, resolver callbacks, mocked grants or alternative pending map exist.

The RPC and embedding controls are the actual native owners on the same
progress loop. These CPU tests do not establish TP/GPU correctness or prove
the complete production runtime is Python-free.
"""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
import gc
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch

_SOURCE = Path(os.environ.get("OMNI_FLOW_SOURCE_DIR", Path(__file__).absolute().parents[5]))
_HELPERS = _SOURCE / "omni_flow/data_flow/tests/native_python"
# The standalone native fixtures intentionally share their exact extension and
# private daemon binding. Use their canonical module name, not a second loader.
if str(_HELPERS) not in sys.path:
    sys.path.insert(0, str(_HELPERS))
import test_native_client as harness
from test_native_grants import configure as configure_grants
from test_native_resources import adapter
from omni_flow.utils.native_runtime.asyncio import call_native


_DTYPES = {torch.float32: "f32", torch.float64: "f64", torch.bfloat16: "bf16",
           torch.float16: "f16", torch.int64: "i64", torch.int32: "i32",
           torch.uint64: "u64", torch.uint8: "u8", torch.bool: "bool"}


def native_spec(value):
    return {"dtype": _DTYPES[value.dtype], "shape": list(value.shape)}


def _configure(config):
    configure_grants(config)
    config["metadata_domain"] = "native-numerical-fixture"
    # Correctness-only capacity; it does not change any production workload.
    cpu = next(pool for pool in config["pools"] if pool["name"] == "cpu")
    cpu.update(slots=1024, page_bytes=64 * 1024)
    # Include real pool + tmp/weights/session budgets; this is correctness capacity.
    config["max_host_bytes"] = 128 * 1024**2
    config["tmp"]["max_cache_entries"] = 4096
    config["registration"].update(max_resources=32, max_pools=32,
        max_slots=32768, max_device_bytes=128 * 1024**2)


class NumericalRequest(SimpleNamespace):
    """SGLang numerical coordinates/results only; native state owns resources."""
    def finished(self):
        return self.finished_reason is not None


class _FixtureRpcBridge:
    """Startup-only binding of actual owners; no Python pending/poll/close."""
    def __init__(self, native, client, progress, scheduler):
        from sglang.srt.integration.rpc import RpcExecutionScope
        self.scheduler = scheduler
        completions = native.NativeRpcCompletions([0], 0)
        completions.bind_sender(scheduler.native_rpc_socket.sender_service(), progress=progress)
        embedding = native.NativeEmbeddingControl(progress=progress)
        embedding.bind_collective(completions)
        embedding.bind_sender(scheduler.native_output_socket.sender_service())
        self.rpc = SimpleNamespace(loop=progress, completions=completions,
            embedding=embedding, _embedding_numerics=self._numerical)
        self.rpc._native_owner = native.NativeSchedulerRpc(self.rpc, scheduler)
        self.handle_embedding_lookup = embedding.bind_request_endpoint(
            client, participant=0, writer=True)
        self.prepare_native_shutdown, self.close_native_resources = native.bind_worker_shutdown(
            self, lambda bridge: None, [], RpcExecutionScope.STAGE_LOCAL)

    @staticmethod
    def _numerical(request):
        raise AssertionError("this generation fixture never submits embedding compute")


class _EngineObserver:
    def __init__(self):
        self.ready = []
        self.delivered = []
        self.rejected = []
        self.failure_outputs = []  # Test-only observations of actual original wire.
        self.output_streamer = SimpleNamespace(stream_output=self._stream)
        import zmq
        from omni_flow.utils.native_runtime.scheduler_transport import bind_scheduler_socket
        self.socket_context = zmq.Context()
        self.output_receiver = self.socket_context.socket(zmq.PULL)
        port = self.output_receiver.bind_to_random_port("tcp://127.0.0.1")
        self.output_socket = self.socket_context.socket(zmq.PUSH)
        self.output_socket.connect(f"tcp://127.0.0.1:{port}")
        self.native_output_socket = bind_scheduler_socket(self.output_socket, duplex=False)
        self.rpc_receiver = self.socket_context.socket(zmq.DEALER)
        rpc_port = self.rpc_receiver.bind_to_random_port("tcp://127.0.0.1")
        self.rpc_socket = self.socket_context.socket(zmq.DEALER)
        self.rpc_socket.connect(f"tcp://127.0.0.1:{rpc_port}")
        self.native_rpc_socket = bind_scheduler_socket(self.rpc_socket, duplex=True)
        self.ipc_channels = SimpleNamespace(recv_from_rpc=self.native_rpc_socket,
            send_to_tokenizer=SimpleNamespace(socket=self.native_output_socket, send_output=self._reject),
            send_to_detokenizer=SimpleNamespace(socket=None))

    def close_test_sockets(self):
        self.native_rpc_socket.close()
        self.native_output_socket.close()
        for socket in (self.rpc_socket, self.rpc_receiver, self.output_socket, self.output_receiver):
            socket.close(linger=0)
        self.socket_context.term()

    def resume_generate_request(self, request):
        self.ready.append(request)

    def _reject_prepared_request(self, request, message, status):
        request.finished_reason = {"message": message, "status_code": status}
        self.rejected.append(request)
        from sglang.srt.managers.io_struct import AbortReq
        self.request_bridge.reject(request, AbortReq(rid=request.rid, finished_reason={
            "type": "abort", "status_code": status, "message": message}))

    def observe_failure_outputs(self, requests):
        import zmq
        from sglang.srt.managers.utils import msgpack_decode_explained
        from sglang.srt.managers.io_struct import AbortReq
        while True:
            try:
                wire = self.output_receiver.recv(zmq.NOBLOCK)
            except zmq.Again:
                break
            output = msgpack_decode_explained(wire)
            assert isinstance(output, AbortReq), type(output)
            assert not output.abort_all
            request = next(request for request in requests if request.rid == output.rid)
            assert request not in self.delivered, "same original terminal frame delivered twice"
            request.finished_reason = output.finished_reason
            self.failure_outputs.append(output)
            self.delivered.append(request)

    def _input_transport_cleanup(self, request):
        # No tensor IPC proxy exists in this in-process numerical fixture.
        return ExitStack()

    def _stream(self, requests, return_logprob):
        # Match SG's output boundary while the original Entries still exist.
        self.request_bridge.publish_outputs(requests)
        self.delivered.extend(requests)

    def _reject(self, output, request):
        self.delivered.append(request)


class NativeBatchFixture:
    """Test-data facade over one actual private MM and original native owner."""
    def __init__(self, *, generation_startup=None, capacity=128):
        # Test startup only: permits a real model-pool declaration before the
        # one original control binds its immutable generation contract.
        self._generation_startup = generation_startup
        self._capacity = capacity

    def __enter__(self):
        try:
            return self._enter()
        except BaseException as primary:
            cleanup = []
            for name in ("scheduler", "control", "progress"):
                owner = getattr(self, name, None)
                if owner is not None:
                    try:
                        owner.close()
                    except BaseException as error:
                        cleanup.append(error)
            engine = getattr(self, "engine", None)
            if engine is not None:
                try:
                    engine.close_test_sockets()
                except BaseException as error:
                    cleanup.append(error)
            if hasattr(self, "resources"):
                async def close_startup():
                    if hasattr(self, "storage_request"):
                        await self._call(self.client, "finish_request_named", name="numerical-storage")
                    await self.resources.close_resources_async()
                try:
                    asyncio.run(close_startup())
                except BaseException as error:
                    cleanup.append(error)
            if hasattr(self, "client"):
                try:
                    self._fixture.__exit__(type(primary), primary, primary.__traceback__)
                except BaseException as error:
                    cleanup.append(error)
            if cleanup:
                raise BaseExceptionGroup("native fixture startup and drain failed", [primary, *cleanup])
            raise

    def _enter(self):
        if harness.native is None or harness.daemon_binary is None:
            raise RuntimeError("set the matched OMNI_FLOW_V2_DAEMON/native bundle for native batch tests")
        self._fixture = harness.fixture(configure=_configure)
        self.client, self.config = self._fixture.__enter__()
        self.native = harness.native
        self.resources = adapter(self.client)
        self.storage_request = self.client.begin_request("numerical-storage")
        self.bundles = []
        self.leases = []
        self.requests = []  # Test result observations; not a runtime pending map.
        self.output_bundles = []
        self.progress = self.native.NativeAsyncLoop()
        self.control = self.native.NativeComputeControl(self.client, self.progress, capacity=self._capacity)
        binding = dict(rank=0, page_size=64, kv_pools=[], kv_enabled=False,
            tp_size=1, attn_tp_size=1, default_cuda_ordinal=0)
        if self._generation_startup is not None:
            binding.update(self._generation_startup(self))
        self.control.bind_generation(self.client, json.dumps(binding), [], compute_device="cpu")
        self.engine = _EngineObserver()
        self.rpc = _FixtureRpcBridge(self.native, self.client, self.progress, self.engine)
        self.scheduler = self.native.NativeGenerationScheduler(
            self.control, self.engine, self.rpc, [], [0], 0,
            emits_output=True,
            generation_sender=self.engine.native_output_socket.sender_service())
        self.engine.request_bridge = self.scheduler
        return self

    def wait(self, condition, *, timeout=15):
        deadline = time.monotonic() + timeout
        while True:
            self.scheduler.poll()
            self.engine.observe_failure_outputs(self.requests)
            # Receiving a frame is not the original Entry retirement receipt.
            undelivered = sum(request not in self.engine.delivered for request in self.requests)
            if condition() and self.control.active_requests <= undelivered:
                break
            if time.monotonic() >= deadline:
                raise AssertionError("original native generation owner did not reach the required state; rejected=" + repr([(request.rid, request.finished_reason) for request in self.engine.rejected]))
            self.scheduler.wait_for_progress()

    async def _call(self, owner, method, **kwargs):
        return await call_native(getattr(owner, method + "_async"),
            self.native.NativeCompletionPort, **kwargs)

    async def _storage(self, fields, *, initialize):
        return (await self._storage_many(fields, initialize=initialize, consumers=1))[0]

    async def _storage_many(self, fields, *, initialize, consumers):
        names = list(fields)
        specs = [native_spec(fields[name]) for name in names]
        bundle = await self.resources.prepare_external_outputs_async(
            self.storage_request, None, names, specs, "cpu")
        self.bundles.append(bundle)
        if initialize:
            grant = await self._call(self.client, "attach_owned_grant",
                capability_json=json.dumps(bundle["capability"]), ordinal=0,
                host=True, read_only=False)
            for index, name in enumerate(names):
                target = torch.utils.dlpack.from_dlpack(grant.dlpack(index, json.dumps(specs[index])))
                target.copy_(fields[name])
                del target
            await self._call(grant, "close")
            # Reader capability comes from the original native operation, not
            # from altering an owner/request/op or a Python ready flag.
            readers = json.loads(await self._call(self.resources._resources,
                "prepare_external_readers_batch", bundles_json=json.dumps([bundle] * consumers)))
            self.bundles.extend(readers)
        else:
            if consumers != 1:
                raise ValueError("an output writer has one original consumer")
            readers = [bundle]
        return [{name: dict(device="cpu", native_tmp=dict(
            capability=reader["capability"], index=index,
            spec=specs[index], read_only=bool(reader["read_only"])))
            for index, name in enumerate(names)} for reader in readers]

    def current(self, fields):
        return self.currents(fields, count=1)[0]

    def currents(self, fields, *, count):
        """Publish actual source allocations, preserving sparse row metadata."""
        if type(count) is not int or not 1 <= count <= 256:
            raise ValueError("current input exports need 1..256 request consumers")
        tensors = {}
        for name, value in fields.items():
            if isinstance(value, dict):
                for index, segment in enumerate(value["segments"]):
                    tensors[f"{name}:segment:{index}"] = segment["tensor"]
            else:
                tensors[name] = value
        exports = asyncio.run(self._storage_many(tensors, initialize=True, consumers=count)) if tensors else [{} for _ in range(count)]
        result = []
        for descriptors in exports:
            projected = {}
            for name, value in fields.items():
                if isinstance(value, dict):
                    projected[name] = dict(rows=value["rows"], dtype=value["dtype"],
                        post_shape=list(value["post_shape"]), segments=[dict(offset=segment["offset"],
                            tensor=descriptors[f"{name}:segment:{index}"])
                            for index, segment in enumerate(value["segments"])])
                else:
                    projected[name] = descriptors[name]
            result.append(projected)
        return result

    def outputs(self, fields):
        descriptors = asyncio.run(self._storage(fields, initialize=False))
        rows = {value["rows"] if isinstance(value, dict) else len(value) for value in fields.values()}
        if len(rows) != 1:
            raise ValueError("output fixture fields need one admitted row budget")
        wire = json.dumps(dict(format="prepared_stream_v1", names=list(fields), max_rows=rows.pop(),
            allocations_by_rank=[{name: value["native_tmp"] for name, value in descriptors.items()}]))
        self.output_bundles.append((wire, self.bundles[-1]))
        return wire

    def history(self, fields, *, page_size=4):
        return self.histories(fields, count=1, page_size=page_size)[0]

    def histories(self, fields, *, count, page_size=4):
        """Publish actual immutable history before exporting native descriptors."""
        if type(count) is not int or count <= 0:
            raise ValueError("history exports need a positive request count")
        exports = count
        rows = {value["rows"] if isinstance(value, dict) else len(value) for value in fields.values()}
        if len(rows) != 1:
            raise ValueError("history fixture fields need one logical row extent")
        count = rows.pop()
        if "fixture_identity" in fields:
            raise ValueError("test field collides with fixture content identity")
        values = dict(fields, fixture_identity=torch.arange(1, count + 1, dtype=torch.int64).view(-1, 1))
        declaration = [dict(name=name,
            dtype=_DTYPES[getattr(torch, value["dtype"])] if isinstance(value, dict) else _DTYPES[value.dtype],
            post_shape=list(value["post_shape"]) if isinstance(value, dict) else list(value.shape[1:]))
            for name, value in values.items()]
        binding = json.loads(self.client.register_history(self.storage_request, json.dumps(dict(
            parameter="numerical-history", revision="v1", page_size=page_size,
            pages=max(64, (count + page_size - 1) // page_size * len(values)),
            input_field="fixture_identity", hash_field="fixture_identity", fields=declaration))))
        provider = self.client.sequence(json.dumps(dict(resource=binding["resource"], fields=binding["fields"],
            page_size=page_size, kv_page_size=64, max_rows=binding["max_rows"],
            input_field="fixture_identity", hash_field="fixture_identity", kv=None,
            participants=[], mode="autoregressive", role=None, ipc=None)))
        async def publish():
            lease = await self._call(provider, "prepare", session="numerical-history",
                request=self.storage_request, budget=1, inputs=values)
            self.leases.append(lease)
            # Content/snapshot may be shared; reader operation ownership may
            # not. Every receiving request independently revokes and drains
            # its export at terminal, including pre-import input failures.
            return [json.loads(await self._call(lease, "export_history"))
                    for _ in range(exports)]
        return asyncio.run(publish())

    def admit_many(self, rows):
        requests = []
        for metadata, ids, group in rows:
            count = metadata.get("prefill_len", 0)
            request = NumericalRequest(rid=f"row-{len(self.requests)}",
                origin_input_ids=list(range(count)) if ids is None else list(ids),
                input_extra_infos=dict(omni_flow=metadata), session_id=None,
                session_params=None, finished_reason=None, finished_output=False,
                output_extra_info={}, return_logprob=False, output_ids=[], finished_len=None)
            if group is not None:
                request.input_extra_infos.update(group_scope="fixture", group_name=group, group_size=2)
            self.requests.append(request)
            requests.append(request)
        self.scheduler.admit_batch(requests)
        self.wait(lambda: all(request in self.engine.ready or request in self.engine.delivered
                              for request in requests))
        # admit_many explicitly constructs NumericalRequest test objects above.
        # Register their numerical use through the SAME production borrow call;
        # actual Tokenized DTO tests admit directly and never enter this facade.
        for request in requests:
            assert type(request) is NumericalRequest
            if request in self.engine.ready:
                self.scheduler.borrow(request, request)
        return requests

    def admit(self, metadata, *, ids=None, group=None):
        return self.admit_many([(metadata, ids, group)])[0]

    def require_ready(self, requests):
        """A numerical scenario must not silently proceed after rejection."""
        for request in requests:
            assert (request in self.engine.ready and request not in self.engine.delivered
                    and isinstance(getattr(request, "native_prepared_request", None),
                                   self.native.NativePreparedRequest)), (
                "numerical fixture request was not admitted", request.rid,
                request.finished_reason,
                [output for output in self.engine.failure_outputs if output.rid == request.rid])

    def read_output(self, wire):
        bundle = next(bundle for value, bundle in self.output_bundles if value == wire)
        async def read():
            reader = json.loads(await self._call(self.resources._resources,
                "prepare_external_readers", bundle_json=json.dumps(bundle)))
            self.bundles.append(reader)
            grant = await self._call(self.client, "attach_owned_grant",
                capability_json=json.dumps(reader["capability"]), ordinal=0,
                host=True, read_only=True)
            result = {}
            for index, name in enumerate(reader["logical_names"]):
                tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(index,
                    json.dumps(reader["specs"][index])))
                result[name] = tensor.clone()
                del tensor
            await self._call(grant, "close")
            return result
        return asyncio.run(read())

    def forward(self, requests, ranges, buffers, *, initialize=None, kernel=None,
                prefill=None, decode=None, pad_ids=(), sample_embedding=False, sample=None,
                auto_finish=True, resource_input_names=None):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        batch = SimpleNamespace(reqs=list(requests), forward_mode=ForwardMode.EXTEND,
            extend_prefix_lens_cpu=[begin for begin, count in ranges],
            extend_seq_lens_cpu=[count for begin, count in ranges],
            encoder_lens_cpu=None, encoder_cached=None, request_cache_input=buffers,
            seq_lens_cpu=torch.tensor([begin + count for begin, count in ranges]))
        driver = self.native.NativeNumericalDriver(self.scheduler,
            kernel or (lambda batch, *args, **kwargs: batch.request_cache_input),
            initialize or (lambda batch: None), None, 0, "cpu", 64, False,
            input_names=list(buffers), allocate_inputs=lambda rows: buffers,
            fill_prefill=prefill, fill_decode=decode, pad_ids=list(pad_ids),
            sample_embedding=sample_embedding, resource_input_names=resource_input_names)
        output = driver.forward(batch, (), {})
        if sample is None and auto_finish:
            batch._omni_numerical_invocation.finish_without_sample(None)
        elif sample is not None:
            tokens, fields = sample
            sampler = self.native.NativeNumericalSampler(lambda *args: tokens, None,
                custom=lambda *args: (tokens, fields))
            batch.sample_result = sampler.run(batch._omni_numerical_invocation, None, batch)
        return batch, output

    def finish(self, request, *, cancelled=False):
        if request in self.engine.delivered:
            return
        if cancelled:
            from sglang.srt.managers.io_struct import AbortReq
            self.scheduler.abort(AbortReq(rid=request.rid, abort_all=False), set())
        else:
            request.finished_reason = {"type": "length"}
            assert self.scheduler.ready_outputs([request]) == []
        self.wait(lambda: request in self.engine.delivered)

    def __exit__(self, kind, error, traceback):
        try:
            for request in self.requests:
                if request not in self.engine.delivered:
                    self.finish(request, cancelled=error is not None)
            assert self.control.active_requests == 0
            self.scheduler.close()
            self.control.close()
            assert self.progress.retained_count == 0
            self.progress.close()
            async def close_storage():
                for lease in reversed(self.leases):
                    await self._call(lease, "close")
                for bundle in reversed(self.bundles):
                    await self.resources.release_external_outputs_async(bundle)
                await self._call(self.client, "finish_request_named", name="numerical-storage")
                await self.resources.close_resources_async()
            asyncio.run(close_storage())
            gc.collect()
            assert harness.call(self.client, "health")["tmp_used_bytes"] == 0
            assert harness.call(self.client, "health")["global_private_quarantined_pages"] == 0
        finally:
            try:
                # Success reaches here after native sender close. A failed
                # assertion/Unknown still closes this isolated test's sockets
                # so Context.term cannot conceal the original drain failure.
                # This does not acknowledge or retire any retained native IO.
                self.engine.close_test_sockets()
            finally:
                # Private MM teardown never represents physical retirement if
                # any assertion/receipt above failed.
                self._fixture.__exit__(kind, error, traceback)
