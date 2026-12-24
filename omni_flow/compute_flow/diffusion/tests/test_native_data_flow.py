"""Diffusion adapters over the same real native sequence/forward owners as LLM."""
import asyncio
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from contextlib import contextmanager
from dataclasses import replace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "data_flow/tests/native_python"))


@contextmanager
def _registered_manager(metadata_mode):
    """Real model registration, resource discovery and publication owner."""
    import test_native_client as base
    from omni_flow.data_flow.client.manager import NativeDataFlowManager
    from omni_flow.compute_flow.utils.kv_resource_projection import KvResourceProjection
    with base.kv_fixture(metadata_mode=metadata_mode) as (registration_client, config):
        model = registration_client.model_pools(json.dumps(dict(resource=dict(
            name="diffusion-test-kv", parameter="diffusion-tests:kv_cache", revision="v1",
            schema="f16", layout="kv", components=[]))))
        components = []
        for name in ("key", "value"):
            layout = dict(version=2, sub_axes=[[name]], slice_axes=[["0"]],
                tensor=dict(page_size=4, mid_shape=[2], post_shape=[4, 8], dtype="f16",
                    dummy_prefix_rows=4, sliding_window=None), codec=dict(kind="l1_block"))
            components.append(model.add_component(json.dumps(dict(layout=layout,
                canonical_layout=layout, page_count=16, device=None,
                resource_group=dict(group_id="full", kind="token_pages", same_slots=True)))))
        base.seal_model(model)
        manifests = base.call(registration_client, "describe_models",
            parameter="diffusion-tests:kv_cache", revision="v1")["models"]
        kv, page_size, ranks = KvResourceProjection.kv_config_from_manifests(manifests)
        manager = NativeDataFlowManager(config=dict(socket=config["socket"],
            model="diffusion-tests", revision="v1", devices={"cpu": dict(weight="weights", tmp="cpu")},
            sequence=dict(kv=kv, kv_page_size=page_size, participants=ranks)))
        manager.configure_sequence_resource_projection(KvResourceProjection)
        try:
            yield manager
        finally:
            asyncio.run(manager.close_resources_async())
            manager._native_client.close()
            for component in components:
                component.close()
            model.close()


@pytest.mark.skipif(not os.environ.get("OMNI_FLOW_V2_DAEMON"), reason="requires native MM daemon")
@pytest.mark.parametrize("mode", ["local", "redis"])
@pytest.mark.parametrize("aborted,cancel_observer", [(False, False), (True, False), (False, True)])
def test_canonical_allocation_publication_and_shared_prefix_read(mode, aborted, cancel_observer):
    import torch
    import test_native_client as base
    from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
    from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
    from omni_flow.data_flow.client.allocation import PageAllocationIntent
    from omni_flow.compute_flow.utils.resource_program import invoke_compute_async
    from ..cache.global_param import KVAllocationRequest
    from ..cache.transaction import KVCommitTransaction, KVPublicationPlan, CanonicalForwardProof, RankForwardFence
    from ..artifacts import FenceRef
    from ..runtime.abort import RequestAbortToken, AbortReason
    from .test_gp_kv_transaction import _layout, _pool, _request
    from unittest.mock import patch

    with _registered_manager(mode) as manager:
        client = manager._native_client
        from ..cache.global_param import GlobalParamKVBinding, KVBindingAlias
        layout = _layout()
        pool = _pool(layout)
        pool = replace(pool, device="cpu", spec=replace(pool.spec,
            shape=(16, *pool.spec.shape[1:]),
            metadata={**pool.spec.metadata.to_dict(), "page_capacity": 16}))
        binding = GlobalParamKVBinding(manager, (KVBindingAlias("kv_cache", "kv_cache", layout, pool, 0, 1),))
        request = _request()
        key = request.request_key
        client.begin_request(key.gc_id, key.session_id)
        client.begin_request("shared-reader", key.session_id)

        async def exercise():
            allocation = await binding.allocate_async("kv_cache", KVAllocationRequest(
                request.request_generation, key.session_id, "branch", 4, 0))
            transaction = KVCommitTransaction(binding, allocation, commit_generation=0, participating_ranks=(0,))
            access = await transaction.begin_canonical_forward_async(device="cpu")
            def fill():
                for grant in access.grants:
                    tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(0, '{"dtype":"u8","shape":[32]}'))
                    tensor.fill_(37)
            await invoke_compute_async(fill)
            await access.record_completion_async()
            assert binding.native_settlement_binding(access) is not None
            assert binding.native_rollback_binding(access) is not None

            async def forbidden(*args):
                raise AssertionError("default MM settlement must directly await Rust Futures")

            transaction._settle_overrides_async = forbidden
            components = layout.component_names
            transaction.record_canonical_forward(CanonicalForwardProof(allocation.allocation_id,
                "a" * 64, ("branch",), (RankForwardFence(0, FenceRef("clean"), components),), True, True))
            token = RequestAbortToken(request.request_generation)
            if aborted:
                from ..cache.transaction import KVCommitAborted
                token.request_abort(AbortReason.CLIENT, observed_ns=1)
                with pytest.raises(KVCommitAborted):
                    await transaction.commit_async(KVPublicationPlan((777,), 0, 4, components, True), abort_token=token)
                # Branch release is deferred to the original request owner.
                # The native cancellation fence must close it before returning.
                import omni_flow_data_flow_v2_native as native
                with pytest.raises(native.NativeCancelled):
                    await manager.finish_request_async(key.gc_id, key.session_id, cancel=True)
                assert allocation.prepared.lease.closed
                await manager.finish_request_async("shared-reader", key.session_id)
                return
            if cancel_observer:
                entered, release = asyncio.Event(), asyncio.Event()
                holders = []
                original_publish = binding.publish_sequence_async

                async def hold_lane():
                    async with binding._io._gate.scope_async(key.session_id):
                        entered.set()
                        await release.wait()

                async def publish(*args, **kwargs):
                    result = await original_publish(*args, **kwargs)
                    holders.append(asyncio.create_task(hold_lane()))
                    await entered.wait()
                    return result

                binding.publish_sequence_async = publish
                pending = asyncio.create_task(transaction.commit_async(
                    KVPublicationPlan((777,), 0, 4, components, True), abort_token=token))
                try:
                    await entered.wait()
                    await asyncio.sleep(.02)
                    pending.cancel()
                    await asyncio.sleep(.02)
                    assert not pending.done(), "observer cancellation must join the original IO fence"
                finally:
                    release.set()
                    await asyncio.gather(*holders)
                with pytest.raises(asyncio.CancelledError):
                    await pending
                from ..cache.transaction import KVCommitState
                assert transaction.state is KVCommitState.COMMITTED
            else:
                receipt = await transaction.commit_async(KVPublicationPlan((777,), 0, 4, components, True),
                    abort_token=token)
                assert receipt.end_len == 4
            # The consumer uses the ordinary LLM/MM sequence interface and
            # physically pins the published page, with no diffusion registry.
            prepared = await binding._io.prepare_async(PrepareRequest(key.session_id, "shared-reader",
                purpose="allocation", history=False, binding="kv_cache", page_size=4,
                allocation_intent=PageAllocationIntent(read_page_ids=(777,), private_pages=1)))
            assert prepared.assignment.read_slots == allocation.writable_slots
            await binding._io.close_prepared_async(prepared)
            await manager.finish_request_async("shared-reader", key.session_id)
            await manager.finish_request_async(key.gc_id, key.session_id)
            assert allocation.prepared.lease.closed
        with patch("concurrent.futures.ThreadPoolExecutor.submit", side_effect=AssertionError("Python IO worker")):
            asyncio.run(asyncio.wait_for(exercise(), 20))
        assert base.call(client, "health")["global_private_reserved_pages"] == 0


@pytest.mark.skipif(not os.environ.get("OMNI_FLOW_V2_DAEMON"), reason="requires native MM daemon")
@pytest.mark.parametrize("mode", ["local", "redis"])
def test_batched_planner_cold_prefix_publication_and_request_drain(mode):
    import torch
    import test_native_client as base
    from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
    from omni_flow.data_flow.client.forward import prepare_forward_accesses_async
    from ..backends.sglang.paged_kv import SglangPagedKVPlanner, PagedKVBranch
    from .test_sglang_paged_kv import _generation
    with _registered_manager(mode) as manager:
        client = manager._native_client
        planner = SglangPagedKVPlanner(manager, param_name="kv_cache", page_size=4,
            page_capacity=16, device="cpu")
        client.begin_request("request", "session")
        class Endpoint:
            supports_native_kv_capabilities = True
            supports_retained_native_kv = True
            def __init__(self):
                self.writers = {}
            async def prepare_workspace_async(self, context, input_bytes, output_bytes, capabilities, **kwargs):
                access = (await prepare_forward_accesses_async(manager,
                    [(capabilities, None, None, 0)], device="cpu"))[0]
                if isinstance(access, BaseException):
                    raise access
                for capability in capabilities:
                    self.writers[json.dumps(capability, sort_keys=True)] = access
                return SimpleNamespace(access=access, slot_bindings=kwargs["native_kv_slot_bindings"])
            async def release_native_kv_async(self, capabilities):
                for capability in capabilities:
                    access = self.writers[json.dumps(capability, sort_keys=True)]
                    if not access.recorded:
                        await access.record_completion_async()
            async def release_workspace_async(self, workspace):
                if not workspace.access.recorded:
                    await workspace.access.record_completion_async()
            def prefill(self, miss, *, prepared_workspace, **kwargs):
                for grant in prepared_workspace.access.grants:
                    tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(0, '{"dtype":"u8","shape":[32]}'))
                    tensor.fill_(29)
        async def exercise():
            endpoint = Endpoint()
            branches = (PagedKVBranch("cold", 4, cacheable_causal_prefix_hash_ids=(11, 12, 13, 14)),
                        PagedKVBranch("private", 4))
            plan = await planner.allocate_async(_generation(), session_id="session", branches=branches)
            await planner.prepare_workspace_async(_generation(), endpoint, 0, 0, plan)
            assert await planner.ensure_prefix_materialized_async(plan, "cold", endpoint.prefill)
            assert not await planner.ensure_prefix_materialized_async(plan, "cold", endpoint.prefill)
            await planner.release_request_async(_generation())
            warm = await planner.allocate_async(_generation(1), session_id="session", branches=branches)
            assert warm.prefix_misses[0] is None
            await planner.release_request_async(_generation(1))
        asyncio.run(asyncio.wait_for(exercise(), 20))
        asyncio.run(manager.finish_request_async("request", "session"))
        assert base.call(client, "health")["global_private_reserved_pages"] == 0
