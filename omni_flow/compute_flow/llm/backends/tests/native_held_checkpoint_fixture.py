"""Original native held-worker/session registry across generation activations.

The fixture only creates test data and numerical buffers. Retain, activation,
checkpoint, reader imports, terminal and final writer release use the original
native owner/typed endpoint; no Python pending or resource event implementation.
"""
import asyncio
import gc
from types import SimpleNamespace
import torch
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from .native_checkpoint_batch_fixture import NativeCheckpointFixture


class NativeHeldCheckpointFixture(NativeCheckpointFixture):
    def __init__(self):
        super().__init__()
        self.held_tickets = []  # immutable original wire identities, test observations only

    def writer(self, *, prefill=64):
        info, resident = super().writer(prefill=prefill)
        info["session_hold"] = True
        self.held_tickets.extend(group["handoff"]["ticket"]
            for group in info["native_forward_handoff"]["groups"])
        return info, resident

    def forward_inputs(self, request, resident, begin, count, *, kernel, hook=None):
        # These are model-plane coordinates, not an allocated SG numerical row.
        # There is deliberately no numerical ReqToTokenPool in this integration.
        if not hasattr(request, "kv"):
            request.kv = SimpleNamespace(mamba_pool_idx=torch.tensor(resident), req_pool_idx=0)
        elif int(request.kv.mamba_pool_idx) != resident:
            raise ValueError("numerical state coordinate differs from original native allocation")
        buffers = {"feature": torch.empty(count, 2)}
        batch = SimpleNamespace(reqs=[request], forward_mode=ForwardMode.EXTEND,
            extend_prefix_lens_cpu=[begin], extend_seq_lens_cpu=[count],
            encoder_lens_cpu=None, encoder_cached=None, request_cache_input=buffers,
            seq_lens_cpu=torch.tensor([begin + count]))
        driver = self.native.NativeNumericalDriver(self.scheduler, kernel, lambda batch: None,
            self.layout(), 0, "cpu", self.page_size, True, state_group="linear_state",
            input_names=["feature"], allocate_inputs=lambda rows: buffers,
            fill_prefill=hook)
        self.drivers.append(driver)
        result = driver.forward(batch, (), {})
        batch._omni_numerical_invocation.finish_without_sample(None)
        return batch, result

    def __exit__(self, kind, error, traceback):
        # Never close an unrelated activation or pretend an Unknown is drained.
        # Join each original request first, then the original held session roots.
        errors = []
        for request in self.requests:
            try:
                self.finish(request, cancelled=error is not None)
            except BaseException as failure:
                errors.append(failure)
        if not errors:
            from sglang.srt.integration.rpc import RpcExecutionScope
            drain_writer, release, _ = self.native.bind_session_management(
                self.client, 0, RpcExecutionScope.STAGE_LOCAL)
            async def drain():
                for ticket in self.held_tickets:
                    try:
                        # Native endpoint captures THIS original held worker.
                        # Python only observes its owned completion receipt.
                        await self._call(drain_writer(ticket=ticket), "wait")
                    except BaseException as failure:
                        errors.append(failure)
                if errors:
                    return
                # This numerical fixture discards private contents rather than
                # publishing a public cache. Like the production controller,
                # choose each original parent's private retirement only after
                # every worker fence. Selection itself performs no IO or ACK;
                # retire_private then seals and joins real IO before release.
                if error is None:
                    for ticket in self.held_tickets:
                        if ticket in self.cancelled_producer_tickets:
                            continue
                        try:
                            matches = [producer for producer in self.producers
                                       if producer.defer_private_retirement(ticket)]
                            assert len(matches) == 1, "held ticket must identify one original producer"
                            await self._call(matches[0], "retire_private")
                        except BaseException as failure:
                            errors.append(failure)
                if errors:
                    return
                for ticket in self.held_tickets:
                    try:
                        await self._call(release(ticket=ticket), "wait")
                        assert self.client.held_forward_worker(ticket, 0) is None
                    except BaseException as failure:
                        errors.append(failure)
            asyncio.run(drain())
        if errors:
            primary = BaseExceptionGroup("held fixture original writer drain failed",
                ([error] if error is not None else []) + errors)
            try:
                super().__exit__(type(primary), primary, primary.__traceback__)
            except BaseException as cleanup:
                raise BaseExceptionGroup("held fixture terminal and original cleanup failed", [primary, cleanup])
            raise primary
        gc.collect()
        return super().__exit__(kind, error, traceback)


def actual_hybrid_request_pool(*, capacity=8, tracking=1, lazy=False):
    """Real SG row allocator, with original native-grant state coordinates.

    Numerical row bookkeeping remains SG Python. MM state ownership does not:
    ExternalStateSlotAllocator reads only the original NativePreparedRequest.
    """
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool, HybridReqToTokenPool
    from sglang.srt.mem_cache.kv.state_storage import StateStorage
    from omni_flow.compute_flow.llm.backends.sglang.slots import ExternalStateSlotAllocator
    pool = object.__new__(HybridReqToTokenPool)
    ReqToTokenPool.__init__(pool, 4, 256, "cpu", False)
    pool.state = StateStorage.empty("mamba")
    pool.mamba_allocator = ExternalStateSlotAllocator(size=capacity, device="cpu")
    pool.req_index_to_mamba_index_mapping = torch.zeros(5, dtype=torch.int32)
    pool.req_index_to_mamba_ping_pong_track_buffer_mapping = torch.full((5, tracking), -1, dtype=torch.int64)
    pool.mamba_pool = SimpleNamespace(replayssm_spec_write_pos=None, replayssm_write_pos=None)
    pool.enable_mamba_extra_buffer = bool(tracking)
    pool.enable_mamba_extra_buffer_lazy = lazy
    pool.mamba_ping_pong_track_buffer_size = tracking
    pool.mamba_initial_tracking_slots = 1 if lazy else tracking
    return pool


class NativeHybridCheckpointFixture(NativeHeldCheckpointFixture):
    """Actual token-page, bounded window-page and state-slot native groups."""
    page_size = 4
    window_size = 8
    state_workspace_slots = 2
