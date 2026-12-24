"""TP test startup over each rank's real MM and the ORIGINAL Gloo CPU group.

No Python collective runs after startup. Resource/terminal/publication agreement
uses NativeCollectiveGroup's existing ProcessGroup through the shared ABI.
This does not establish GPU or cross-node transport correctness.
"""
import json
from types import SimpleNamespace
import torch
from .native_request_batch_fixture import (
    NativeBatchFixture, _EngineObserver, _configure, harness, adapter,
)


class _CollectiveRpcBridge:
    """Weak-referenceable endpoint facade; original native owners do all work."""
    def __init__(self, *, scheduler, rpc):
        self.scheduler = scheduler
        self.rpc = rpc


class NativeCollectiveBatchFixture(NativeBatchFixture):
    def __init__(self, rank, cpu_group, *, numerical_pool=None):
        super().__init__()
        self.rank, self.cpu_group, self.numerical_pool = rank, cpu_group, numerical_pool

    def _enter(self):
        from sglang.srt.integration.rpc import RpcExecutionScope
        self._fixture = harness.fixture(configure=_configure)
        self.client, self.config = self._fixture.__enter__()
        self.native = harness.native
        self.resources = adapter(self.client)
        self.storage_request = self.client.begin_request("numerical-storage")
        self.bundles, self.leases, self.requests, self.output_bundles = [], [], [], []
        self.progress = self.native.NativeAsyncLoop()
        self.control = self.native.NativeComputeControl(self.client, self.progress, capacity=128)
        self.control.bind_generation(self.client, json.dumps(dict(rank=self.rank,
            page_size=64, kv_pools=[], kv_enabled=False, tp_size=2, attn_tp_size=2,
            default_cuda_ordinal=0)), [], compute_device="cpu")
        self.collective = self.native.NativeCollectiveGroup(self.cpu_group, [0, 1], self.rank)
        service = self.collective.export_service()
        self.engine = _EngineObserver()
        completions = self.native.NativeRpcCompletions([0, 1], self.rank, service)
        completions.bind_sender(self.engine.native_rpc_socket.sender_service()
            if self.rank == 0 else None, progress=self.progress)
        embedding = self.native.NativeEmbeddingControl(progress=self.progress)
        embedding.bind_collective(completions)
        embedding.bind_sender(self.engine.native_output_socket.sender_service() if self.rank == 0 else None)
        self.rpc = _CollectiveRpcBridge(scheduler=self.engine, rpc=SimpleNamespace(
            loop=self.progress, completions=completions, embedding=embedding,
            _embedding_numerics=lambda request: (_ for _ in ()).throw(
                AssertionError("no embedding compute is submitted by this fixture"))))
        self.rpc.handle_embedding_lookup = embedding.bind_request_endpoint(
            self.client, participant=self.rank, writer=self.rank == 0)
        self.rpc.prepare_native_shutdown, self.rpc.close_native_resources = self.native.bind_worker_shutdown(
            self.rpc, lambda bridge: None, [], RpcExecutionScope.STAGE_LOCAL)
        self.rpc.rpc._native_owner = self.native.NativeSchedulerRpc(self.rpc.rpc, self.engine)
        slots = None
        if self.numerical_pool is not None:
            from omni_flow.compute_flow.llm.backends.sglang.native_driver_binding import bind_numerical_slot_release
            slots = bind_numerical_slot_release(self.numerical_pool)
        self.scheduler = self.native.NativeGenerationScheduler(self.control, self.engine,
            self.rpc, [], [0, 1], self.rank, service, emits_output=self.rank == 0,
            generation_sender=self.engine.native_output_socket.sender_service()
                if self.rank == 0 else None, numerical_slots=slots)
        self.engine.request_bridge = self.scheduler
        return self

    def forward(self, requests, ranges, buffers, *, prefill=None, auto_finish=True, sample=None):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        batch = SimpleNamespace(reqs=list(requests), forward_mode=ForwardMode.EXTEND,
            extend_prefix_lens_cpu=[begin for begin, _ in ranges],
            extend_seq_lens_cpu=[count for _, count in ranges],
            encoder_lens_cpu=None, encoder_cached=None, request_cache_input=buffers,
            seq_lens_cpu=torch.tensor([begin + count for begin, count in ranges]))
        driver = self.native.NativeNumericalDriver(self.scheduler,
            lambda batch: batch.request_cache_input, lambda batch: None,
            None, self.rank, "cpu", 64, False, input_names=list(buffers),
            allocate_inputs=lambda rows: buffers, fill_prefill=prefill)
        result = driver.forward(batch, (), {})
        if sample is not None:
            tokens, fields = sample
            sampler = self.native.NativeNumericalSampler(lambda *args: tokens, None,
                custom=lambda *args: (tokens, fields))
            batch.sample_result = sampler.run(batch._omni_numerical_invocation, None, batch)
        elif auto_finish:
            batch._omni_numerical_invocation.finish_without_sample(None)
        return batch, result

    def finish(self, request, *, cancelled=False):
        if not self.control.active_requests:
            return
        from sglang.srt.managers.io_struct import AbortReq
        if cancelled:
            self.scheduler.abort(AbortReq(rid=request.rid), set())
        else:
            request.finished_reason = {"type": "length"}
            self.scheduler.ready_outputs([request])
        if self.rank == 0:
            self.wait(lambda: request in self.engine.delivered)
        else:
            self.wait(lambda: self.control.active_requests == 0)
